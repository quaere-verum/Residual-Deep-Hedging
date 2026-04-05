from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time

import torch
from torch import Tensor

from reshedge.execution.hedging_engine import StateEnricher
from reshedge.markets.base import OuterMarketModel
from reshedge.policies.base import HedgePolicy
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.simulation.simulation_state import SimulationState

InventorySampler = Callable[[Tensor, torch.Generator | None], Tensor]
StateTarget = Callable[[SimulationState], Tensor]
LossFn = Callable[[Tensor, Tensor], Tensor]


@dataclass(slots=True)
class PretrainingSummary:
    train_losses: list[float]
    val_losses: list[float]
    learning_rates: list[float]
    best_val_loss: float
    best_iteration: int
    stopped_early: bool
    stop_reason: str
    elapsed_seconds: float


def _get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def zero_inventory_sampler(
    reference: Tensor,
    generator: torch.Generator | None = None,
) -> Tensor:
    del generator
    return torch.zeros_like(reference)


def make_uniform_inventory_sampler(max_abs_inventory: float) -> InventorySampler:
    if max_abs_inventory < 0.0:
        raise ValueError("max_abs_inventory must be non-negative.")

    def sample(
        reference: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if max_abs_inventory == 0.0:
            return torch.zeros_like(reference)
        uniforms = torch.rand(
            reference.shape,
            device=reference.device,
            dtype=reference.dtype,
            generator=generator,
        )
        return (2.0 * uniforms - 1.0) * max_abs_inventory

    return sample


def make_state_tensor_target(field_name: str) -> StateTarget:
    def target(state: SimulationState) -> Tensor:
        value = getattr(state, field_name)
        if value is None:
            raise RuntimeError(f"state.{field_name} is required for the supervised target.")
        return value

    return target


class StateSupervisedPretrainer:
    """Supervised pretrainer over decision-time simulation states."""

    def __init__(
        self,
        *,
        model: OuterMarketModel,
        policy: HedgePolicy,
        optimizer: torch.optim.Optimizer,
        target: StateTarget,
        state_enricher: StateEnricher | None = None,
        inventory_sampler: InventorySampler = zero_inventory_sampler,
        loss_fn: LossFn | None = None,
    ) -> None:
        self.model = model
        self.policy = policy
        self.optimizer = optimizer
        self.target = target
        self.state_enricher = state_enricher
        self.inventory_sampler = inventory_sampler
        self.loss_fn = loss_fn or torch.nn.MSELoss()

        self.control_grid: SimulationGrid | None = None

    def set_control_grid(self, control_grid: SimulationGrid) -> None:
        self.control_grid = control_grid
        self.model.bind(control_grid)

    def evaluate_loss(
        self,
        simulated: SimulationResult,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return self._supervised_loss(simulated, generator=generator)

    def train(
        self,
        *,
        n_iterations: int,
        batch_size: int,
        val_batch_size: int = 4096,
        validate_every: int = 5,
        early_stopping_patience: int = 15,
        early_stopping_min_delta: float = 1e-3,
        early_stopping_warmup: int = 10,
        lr_decay_factor: float = 0.5,
        lr_patience: int = 5,
        min_learning_rate: float = 1e-5,
        max_grad_norm: float | None = 2.0,
        crn_refresh_freq: int | None = 50,
        verbose: bool = False,
    ) -> PretrainingSummary:
        if n_iterations <= 0:
            raise ValueError("n_iterations must be strictly positive.")
        if batch_size <= 0 or val_batch_size <= 0:
            raise ValueError("batch_size and val_batch_size must be strictly positive.")
        if validate_every <= 0:
            raise ValueError("validate_every must be strictly positive.")
        if self.control_grid is None:
            raise RuntimeError("Call set_control_grid(control_grid) before train().")

        train_losses: list[float] = []
        val_losses: list[float] = []
        learning_rates: list[float] = []

        best_val_loss = float("inf")
        best_iteration = -1
        best_policy_state: dict[str, Tensor] | None = None
        no_improvement_count = 0
        stopped_early = False
        stop_reason = "reached_max_iterations"

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=lr_decay_factor,
            patience=lr_patience,
            threshold=early_stopping_min_delta,
            threshold_mode="abs",
            min_lr=min_learning_rate,
        )

        with torch.no_grad():
            validation_simulation = self.model.simulate(batch_size=val_batch_size)
            training_simulation = self.model.simulate(batch_size=batch_size)

        start_time = time.perf_counter()

        for iteration in range(n_iterations):
            self.policy.train()
            self.optimizer.zero_grad(set_to_none=True)

            if crn_refresh_freq and iteration > 0 and iteration % crn_refresh_freq == 0:
                with torch.no_grad():
                    training_simulation = self.model.simulate(batch_size=batch_size)

            loss = self._supervised_loss(training_simulation)
            loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_grad_norm)
            self.optimizer.step()

            train_loss_value = float(loss.item())
            train_losses.append(train_loss_value)
            learning_rates.append(_get_learning_rate(self.optimizer))

            message = (
                f"pretrain_iter={iteration}, train_loss={train_loss_value:.6f}, "
                f"lr={learning_rates[-1]:.6g}"
            )

            if iteration % validate_every == 0:
                self.policy.eval()
                with torch.no_grad():
                    validation_loss = self._supervised_loss(validation_simulation)

                val_loss_value = float(validation_loss.item())
                val_losses.append(val_loss_value)

                lr_before = _get_learning_rate(self.optimizer)
                scheduler.step(val_loss_value)
                lr_after = _get_learning_rate(self.optimizer)

                improved = val_loss_value < best_val_loss - early_stopping_min_delta
                if improved:
                    best_val_loss = val_loss_value
                    best_iteration = iteration
                    no_improvement_count = 0
                    best_policy_state = {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in self.policy.state_dict().items()
                    }
                elif iteration >= early_stopping_warmup:
                    no_improvement_count += 1

                if lr_after < lr_before - 1e-15 and best_policy_state is not None:
                    self.policy.load_state_dict(best_policy_state)
                    message += ", reloaded_best_checkpoint=True"

                message += f", val_loss={val_loss_value:.6f}, best_val={best_val_loss:.6f}"

                if (
                    iteration >= early_stopping_warmup
                    and no_improvement_count >= early_stopping_patience
                ):
                    stopped_early = True
                    stop_reason = "validation_plateau"
                    if verbose:
                        print(message)
                    break

                if (
                    iteration >= early_stopping_warmup
                    and _get_learning_rate(self.optimizer) <= min_learning_rate + 1e-12
                    and no_improvement_count > 0
                ):
                    stopped_early = True
                    stop_reason = "min_learning_rate_reached"
                    if verbose:
                        print(message)
                    break

            if verbose:
                print(message)

        if best_policy_state is not None:
            self.policy.load_state_dict(best_policy_state)

        elapsed_seconds = time.perf_counter() - start_time
        return PretrainingSummary(
            train_losses=train_losses,
            val_losses=val_losses,
            learning_rates=learning_rates,
            best_val_loss=best_val_loss,
            best_iteration=best_iteration,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            elapsed_seconds=elapsed_seconds,
        )

    def _supervised_loss(
        self,
        simulated: SimulationResult,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        control_grid = self._require_control_grid()
        if simulated.spot.ndim != 2:
            raise ValueError("simulated.spot must have shape (batch_size, num_times).")
        if simulated.spot.shape[1] != control_grid.num_times():
            raise ValueError("simulated.spot does not match the bound control grid.")

        per_time_losses: list[Tensor] = []
        for time_idx in range(control_grid.num_times()):
            state = self._state_at_time(
                simulated,
                time_idx=time_idx,
                generator=generator,
            )
            prediction = self.policy(state)
            target = self.target(state).detach()
            per_time_losses.append(self.loss_fn(prediction, target))
        return torch.stack(per_time_losses).mean()

    def _state_at_time(
        self,
        simulated: SimulationResult,
        *,
        time_idx: int,
        generator: torch.Generator | None = None,
    ) -> SimulationState:
        control_grid = self._require_control_grid()
        spot_t = simulated.spot[:, time_idx]
        previous_idx = time_idx if time_idx == 0 else time_idx - 1
        previous_spot = simulated.spot[:, previous_idx]
        log_return = torch.zeros_like(spot_t)
        if time_idx > 0:
            log_return = torch.log(spot_t / previous_spot)

        current_time = float(control_grid.time_grid[time_idx].item())
        prev_time = float(control_grid.time_grid[previous_idx].item())
        next_time = (
            float(control_grid.time_grid[time_idx + 1].item())
            if time_idx + 1 < control_grid.num_times()
            else current_time
        )

        state = SimulationState(
            spot=spot_t,
            spot_previous=previous_spot,
            variance=(
                simulated.variance[:, time_idx]
                if simulated.variance is not None
                else None
            ),
            short_rate=(
                simulated.short_rate[:, time_idx]
                if simulated.short_rate is not None
                else None
            ),
            quoted_surface=(
                simulated.quoted_surface.at_time(time_idx)
                if simulated.quoted_surface is not None
                else None
            ),
            inventory=self.inventory_sampler(spot_t, generator),
            log_return=log_return,
            t_prev=prev_time,
            t=current_time,
            t_next=next_time,
        )
        if self.state_enricher is not None:
            maybe_state = self.state_enricher(state)
            if maybe_state is not None:
                state = maybe_state
        return state

    def _require_control_grid(self) -> SimulationGrid:
        if self.control_grid is None:
            raise RuntimeError("Call set_control_grid(control_grid) before pretraining.")
        return self.control_grid
