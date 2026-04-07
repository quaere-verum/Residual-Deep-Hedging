from __future__ import annotations

from collections.abc import Callable

import torch

from reshedge.execution.constraints import apply_position_limit
from reshedge.execution.costs import proportional_transaction_cost
from reshedge.execution.hedge_result import HedgeResult
from reshedge.policies.base import HedgePolicy
from reshedge.products.base import Product
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.simulation.simulation_state import SimulationState

StateEnricher = Callable[[SimulationState], SimulationState | None]


class HedgingEngine:
    """Differentiable discrete-time hedging engine with frictions."""

    def __init__(
        self,
        *,
        product: Product,
        policy: HedgePolicy,
        initial_cash: float = 0.0,
        transaction_cost_rate: float = 0.0,
        max_abs_position: float | None = None,
        state_enricher: StateEnricher | None = None,
    ) -> None:
        if transaction_cost_rate < 0.0:
            raise ValueError("transaction_cost_rate must be non-negative.")
        if max_abs_position is not None and max_abs_position <= 0.0:
            raise ValueError("max_abs_position must be strictly positive when provided.")

        self.product = product
        self.policy = policy
        self.initial_cash = initial_cash
        self.transaction_cost_rate = transaction_cost_rate
        self.max_abs_position = max_abs_position
        self.state_enricher = state_enricher

        self._control_grid: SimulationGrid | None = None
        self._master_grid: SimulationGrid | None = None
        self._decision_times: torch.Tensor | None = None
        self._decision_indices: torch.Tensor | None = None
        self._maturity_time: float | None = None
        self._maturity_index: int | None = None

    def bind(self, control_grid: SimulationGrid) -> None:
        maturity = self.product.final_maturity()
        if not torch.isclose(
            control_grid.time_grid[0],
            torch.zeros(
                (),
                dtype=control_grid.time_grid.dtype,
                device=control_grid.time_grid.device,
            ),
        ):
            raise ValueError("control_grid must start at time 0.0.")
        if torch.any(control_grid.time_grid > maturity):
            raise ValueError("control_grid cannot extend beyond product maturity.")

        self._control_grid = control_grid
        self._master_grid = control_grid.merge(self.product.get_timegrid())
        self.product.bind(self._master_grid)

        maturity_tensor = torch.tensor(
            [maturity],
            dtype=self._master_grid.time_grid.dtype,
            device=self._master_grid.time_grid.device,
        )
        self._maturity_time = maturity
        self._maturity_index = int(
            self._master_grid.find_times_in_grid(maturity_tensor).item()
        )

        is_maturity = torch.isclose(
            control_grid.time_grid,
            torch.tensor(
                maturity,
                dtype=control_grid.time_grid.dtype,
                device=control_grid.time_grid.device,
            ),
        )
        self._decision_times = control_grid.time_grid[~is_maturity]
        if self._decision_times.numel() == 0:
            raise ValueError("control_grid must contain at least one decision time before maturity.")
        self._decision_indices = self._master_grid.find_times_in_grid(self._decision_times)

    def require_master_grid(self) -> SimulationGrid:
        if self._master_grid is None:
            raise RuntimeError("Call bind(control_grid) before requesting the master grid.")
        return self._master_grid

    def run(self, simulated: SimulationResult) -> HedgeResult:
        if self._master_grid is None or self._decision_indices is None:
            raise RuntimeError("Call bind(control_grid) before run().")

        spot_paths = simulated.spot
        if spot_paths.ndim != 2:
            raise ValueError("simulated.spot must have shape (batch_size, num_times).")
        if spot_paths.shape[1] != self._master_grid.num_times():
            raise ValueError("simulated.spot does not match the bound master grid.")

        batch_size = spot_paths.shape[0]
        device = spot_paths.device
        dtype = spot_paths.dtype
        num_decisions = int(self._decision_indices.numel())
        num_events = num_decisions + 1

        cash = torch.full(
            (batch_size,),
            self.initial_cash,
            device=device,
            dtype=dtype,
        )
        inventory = torch.zeros((batch_size,), device=device, dtype=dtype)
        running_min_spot = spot_paths[:, 0].clone()

        inventory_path = torch.zeros((batch_size, num_events), device=device, dtype=dtype)
        trade_path = torch.zeros((batch_size, num_events), device=device, dtype=dtype)
        cost_path = torch.zeros((batch_size, num_events), device=device, dtype=dtype)
        wealth_path = torch.zeros((batch_size, num_events), device=device, dtype=dtype)
        benchmark_delta_path: torch.Tensor | None = None

        decision_times = self._decision_times
        assert decision_times is not None

        for decision_idx in range(num_decisions):
            grid_index = int(self._decision_indices[decision_idx].item())
            time_t = float(decision_times[decision_idx].item())
            prev_time = float(decision_times[decision_idx - 1].item()) if decision_idx > 0 else time_t
            next_time = (
                float(decision_times[decision_idx + 1].item())
                if decision_idx + 1 < num_decisions
                else float(self._maturity_time)
            )

            spot_t = spot_paths[:, grid_index]
            running_min_spot = torch.minimum(running_min_spot, spot_t)
            previous_grid_index = (
                int(self._decision_indices[decision_idx - 1].item())
                if decision_idx > 0
                else grid_index
            )
            previous_spot = spot_paths[:, previous_grid_index]
            log_return = torch.zeros_like(spot_t)
            if decision_idx > 0:
                log_return = torch.log(spot_t / previous_spot)

            state = SimulationState(
                spot=spot_t,
                spot_previous=previous_spot,
                running_min_spot=running_min_spot,
                variance=(
                    simulated.variance[:, grid_index]
                    if simulated.variance is not None
                    else None
                ),
                short_rate=(
                    simulated.short_rate[:, grid_index]
                    if simulated.short_rate is not None
                    else None
                ),
                quoted_surface=(
                    simulated.quoted_surface.at_time(grid_index)
                    if simulated.quoted_surface is not None
                    else None
                ),
                inventory=inventory,
                log_return=log_return,
                t_prev=prev_time,
                t=time_t,
                t_next=next_time,
            )
            barrier_level = getattr(self.product, "barrier", None)
            if barrier_level is not None:
                barrier_tensor = torch.as_tensor(
                    barrier_level,
                    device=device,
                    dtype=dtype,
                ).expand_as(spot_t)
                state.barrier_alive = running_min_spot > barrier_tensor
            if self.state_enricher is not None:
                maybe_state = self.state_enricher(state)
                if maybe_state is not None:
                    state = maybe_state

            target_inventory = self.policy(state)
            constrained_inventory = apply_position_limit(
                target_inventory=target_inventory,
                max_abs_position=self.max_abs_position,
            )
            trade = constrained_inventory - inventory
            transaction_cost = proportional_transaction_cost(
                spot=spot_t,
                trade=trade,
                rate=self.transaction_cost_rate,
            )

            cash = cash - trade * spot_t - transaction_cost
            inventory = constrained_inventory

            inventory_path[:, decision_idx] = inventory
            trade_path[:, decision_idx] = trade
            cost_path[:, decision_idx] = transaction_cost
            wealth_path[:, decision_idx] = cash + inventory * spot_t

            if state.bs_delta is not None:
                if benchmark_delta_path is None:
                    benchmark_delta_path = torch.zeros(
                        (batch_size, num_decisions),
                        device=device,
                        dtype=dtype,
                    )
                benchmark_delta_path[:, decision_idx] = state.bs_delta.to(
                    device=device,
                    dtype=dtype,
                )

        maturity_index = self._maturity_index
        assert maturity_index is not None
        final_spot = spot_paths[:, maturity_index]
        liquidation_trade = -inventory
        liquidation_cost = proportional_transaction_cost(
            spot=final_spot,
            trade=liquidation_trade,
            rate=self.transaction_cost_rate,
        )
        cash = cash - liquidation_trade * final_spot - liquidation_cost
        inventory = inventory + liquidation_trade

        inventory_path[:, -1] = inventory
        trade_path[:, -1] = liquidation_trade
        cost_path[:, -1] = liquidation_cost
        wealth_path[:, -1] = cash

        payoff = self.product.compute_payoff(simulated)
        pnl = cash - payoff
        return HedgeResult(
            pnl=pnl,
            terminal_wealth=cash,
            payoff=payoff,
            inventory_path=inventory_path,
            trade_path=trade_path,
            transaction_cost_path=cost_path,
            wealth_path=wealth_path,
            benchmark_delta_path=benchmark_delta_path,
        )
