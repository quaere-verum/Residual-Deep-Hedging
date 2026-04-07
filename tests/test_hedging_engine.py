from __future__ import annotations

import unittest

import torch

from reshedge.execution.hedging_engine import HedgingEngine
from reshedge.policies.base import HedgePolicy
from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.products.down_and_out_european_put import DownAndOutEuropeanPut
from reshedge.products.european_put import EuropeanPut
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.simulation.simulation_state import SimulationState


class ConstantPolicy(HedgePolicy):
    def __init__(self, target_inventory: float) -> None:
        super().__init__()
        self.register_buffer("target_inventory", torch.tensor(target_inventory))

    def forward(self, state: SimulationState) -> torch.Tensor:
        if state.spot is None:
            raise RuntimeError("state.spot is required.")
        return torch.full_like(state.spot, self.target_inventory.item())


class TestHedgingEngine(unittest.TestCase):
    def test_zero_trade_policy_produces_zero_costs(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=100.0)
        engine = HedgingEngine(
            product=product,
            policy=ConstantPolicy(0.0),
            transaction_cost_rate=1e-2,
        )
        engine.bind(SimulationGrid(time_grid=torch.tensor([0.0, 0.5])))

        simulated = SimulationResult(
            spot=torch.tensor(
                [
                    [100.0, 90.0, 80.0],
                    [100.0, 110.0, 120.0],
                ]
            )
        )

        result = engine.run(simulated)

        torch.testing.assert_close(result.transaction_cost_path, torch.zeros_like(result.transaction_cost_path))
        torch.testing.assert_close(result.inventory_path, torch.zeros_like(result.inventory_path))
        torch.testing.assert_close(result.payoff, torch.tensor([20.0, 0.0]))
        torch.testing.assert_close(result.pnl, torch.tensor([-20.0, 0.0]))

    def test_self_financing_accounting_with_transaction_costs(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=1.0)
        engine = HedgingEngine(
            product=product,
            policy=ConstantPolicy(1.0),
            transaction_cost_rate=1e-2,
        )
        engine.bind(SimulationGrid(time_grid=torch.tensor([0.0])))

        simulated = SimulationResult(spot=torch.tensor([[100.0, 120.0]]))

        result = engine.run(simulated)

        torch.testing.assert_close(result.trade_path, torch.tensor([[1.0, -1.0]]))
        torch.testing.assert_close(result.transaction_cost_path, torch.tensor([[1.0, 1.2]]))
        torch.testing.assert_close(result.inventory_path, torch.tensor([[1.0, 0.0]]))
        torch.testing.assert_close(result.terminal_wealth, torch.tensor([17.8]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(result.pnl, torch.tensor([17.8]), atol=1e-5, rtol=0.0)

    def test_hard_position_limit_is_enforced(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=1.0)
        engine = HedgingEngine(
            product=product,
            policy=ConstantPolicy(2.0),
            max_abs_position=0.5,
        )
        engine.bind(SimulationGrid(time_grid=torch.tensor([0.0])))

        simulated = SimulationResult(spot=torch.tensor([[100.0, 100.0]]))

        result = engine.run(simulated)

        torch.testing.assert_close(result.inventory_path, torch.tensor([[0.5, 0.0]]))
        torch.testing.assert_close(result.trade_path, torch.tensor([[0.5, -0.5]]))

    def test_state_enricher_can_supply_bs_delta_to_policy(self) -> None:
        def enrich_state(state: SimulationState) -> None:
            assert state.spot is not None
            state.bs_delta = torch.full_like(state.spot, 0.3)
            return None

        product = EuropeanPut(maturity=1.0, strike=1.0)
        engine = HedgingEngine(
            product=product,
            policy=BSDeltaPolicy(),
            state_enricher=enrich_state,
        )
        engine.bind(SimulationGrid(time_grid=torch.tensor([0.0, 0.5])))

        simulated = SimulationResult(spot=torch.tensor([[100.0, 110.0, 120.0]]))

        result = engine.run(simulated)

        torch.testing.assert_close(result.inventory_path, torch.tensor([[0.3, 0.3, 0.0]]))
        self.assertIsNotNone(result.benchmark_delta_path)
        torch.testing.assert_close(
            result.benchmark_delta_path,
            torch.tensor([[0.3, 0.3]]),
        )

    def test_barrier_state_is_visible_after_knockout_and_recovery(self) -> None:
        def enrich_state(state: SimulationState) -> None:
            assert state.spot is not None
            assert state.barrier_alive is not None
            state.bs_delta = state.barrier_alive.to(dtype=state.spot.dtype)
            return None

        product = DownAndOutEuropeanPut(maturity=1.0, strike=100.0, barrier=90.0)
        engine = HedgingEngine(
            product=product,
            policy=BSDeltaPolicy(),
            state_enricher=enrich_state,
        )
        engine.bind(SimulationGrid(time_grid=torch.tensor([0.0, 0.5])))

        simulated = SimulationResult(spot=torch.tensor([[100.0, 85.0, 95.0]]))

        result = engine.run(simulated)

        torch.testing.assert_close(result.inventory_path, torch.tensor([[1.0, 0.0, 0.0]]))
        assert result.benchmark_delta_path is not None
        torch.testing.assert_close(
            result.benchmark_delta_path,
            torch.tensor([[1.0, 0.0]]),
        )


if __name__ == "__main__":
    unittest.main()
