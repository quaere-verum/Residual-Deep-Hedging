from __future__ import annotations

import unittest

import torch

from reshedge.execution.hedging_engine import HedgingEngine
from reshedge.markets.base import OuterMarketModel
from reshedge.markets.gbm import GBMModel, GBMParameters
from reshedge.policies.base import HedgePolicy
from reshedge.products.base import Product
from reshedge.risk.base import RiskMeasure
from reshedge.risk.mse import MSERisk
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.training.trainer import HedgingTrainer


class ZeroPayoffProduct(Product):
    def __init__(self, *, maturity: float) -> None:
        super().__init__()
        self._maturity = maturity

    def get_timegrid(self) -> SimulationGrid:
        return SimulationGrid(time_grid=torch.tensor([self._maturity], dtype=torch.float32))

    def bind(self, simulation_grid: SimulationGrid) -> None:
        self._simulation_grid = simulation_grid
        simulation_grid.find_times_in_grid(torch.tensor([self._maturity], dtype=simulation_grid.time_grid.dtype))

    def compute_payoff(self, simulated: SimulationResult) -> torch.Tensor:
        return torch.zeros(simulated.spot.shape[0], device=simulated.spot.device, dtype=simulated.spot.dtype)

    def final_maturity(self) -> float:
        return self._maturity


class TrainableConstantPolicy(HedgePolicy):
    def __init__(self, initial_inventory: float) -> None:
        super().__init__()
        self.target_inventory = torch.nn.Parameter(torch.tensor(initial_inventory, dtype=torch.float32))

    def forward(self, state):  # type: ignore[override]
        if state.spot is None:
            raise RuntimeError("state.spot is required.")
        return self.target_inventory.expand_as(state.spot)


class LoadCountingPolicy(HedgePolicy):
    def __init__(self, initial_value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(initial_value, dtype=torch.float32))
        self.load_state_dict_calls = 0

    def forward(self, state):  # type: ignore[override]
        if state.spot is None:
            raise RuntimeError("state.spot is required.")
        return self.weight.expand_as(state.spot)

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        self.load_state_dict_calls += 1
        return super().load_state_dict(state_dict, strict=strict)


class DummyOuterModel(OuterMarketModel):
    def bind(self, simulation_grid: SimulationGrid) -> None:
        self._simulation_grid = simulation_grid

    def simulate(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> object:
        del batch_size, generator
        self.require_bound_grid()
        return object()


class DummyHedgingEngine:
    def __init__(self, policy: LoadCountingPolicy) -> None:
        self.policy = policy
        self._control_grid: SimulationGrid | None = None

    def bind(self, control_grid: SimulationGrid) -> None:
        self._control_grid = control_grid

    def require_master_grid(self) -> SimulationGrid:
        if self._control_grid is None:
            raise RuntimeError("Call bind(control_grid) before require_master_grid().")
        return self._control_grid

    def run(self, simulated: object) -> torch.Tensor:
        del simulated
        return self.policy.weight


class ScheduledValidationRisk(RiskMeasure):
    def __init__(
        self,
        *,
        policy: LoadCountingPolicy,
        training_target: float,
        validation_losses: list[float],
    ) -> None:
        super().__init__()
        self.policy = policy
        self.training_target = training_target
        self.validation_losses = validation_losses
        self.validation_index = 0

    def evaluate(self, hedge_result: torch.Tensor) -> torch.Tensor:
        del hedge_result
        if torch.is_grad_enabled():
            target = self.policy.weight.new_tensor(self.training_target)
            return (self.policy.weight - target).square()
        if self.validation_index >= len(self.validation_losses):
            raise RuntimeError("Ran out of scheduled validation losses.")
        value = self.policy.weight.new_tensor(
            self.validation_losses[self.validation_index]
        )
        self.validation_index += 1
        return value


class TestHedgingTrainer(unittest.TestCase):
    def test_trainer_reduces_constant_policy_risk(self) -> None:
        torch.manual_seed(0)

        model = GBMModel(GBMParameters(s0=100.0, mu=0.0, sigma=0.2))
        product = ZeroPayoffProduct(maturity=1.0)
        policy = TrainableConstantPolicy(initial_inventory=1.0)
        engine = HedgingEngine(
            product=product,
            policy=policy,
            transaction_cost_rate=0.0,
        )
        optimizer = torch.optim.Adam(policy.parameters(), lr=0.1)
        trainer = HedgingTrainer(
            model=model,
            hedging_engine=engine,
            risk_measure=MSERisk(),
            optimizer=optimizer,
        )
        trainer.set_control_grid(SimulationGrid(time_grid=torch.tensor([0.0], dtype=torch.float32)))

        with torch.no_grad():
            baseline_loss = trainer.risk_measure.evaluate(
                engine.run(model.simulate(batch_size=2048))
            )

        summary = trainer.train(
            n_iterations=40,
            batch_size=2048,
            val_batch_size=2048,
            validate_every=2,
            early_stopping_patience=20,
            early_stopping_warmup=5,
            crn_refresh_freq=None,
            verbose=False,
        )

        with torch.no_grad():
            final_loss = trainer.risk_measure.evaluate(
                engine.run(model.simulate(batch_size=2048))
            )

        self.assertGreater(len(summary.train_losses), 0)
        self.assertGreater(len(summary.val_losses), 0)
        self.assertTrue(summary.best_iteration >= 0)
        self.assertLess(float(final_loss), float(baseline_loss))
        self.assertLess(abs(float(policy.target_inventory.detach())), 0.25)

    def test_checkpoint_tracking_starts_after_warmup(self) -> None:
        policy = LoadCountingPolicy(initial_value=0.0)
        trainer = HedgingTrainer(
            model=DummyOuterModel(),
            hedging_engine=DummyHedgingEngine(policy),
            risk_measure=ScheduledValidationRisk(
                policy=policy,
                training_target=10.0,
                validation_losses=[10.0, 9.0, 8.0, 8.1],
            ),
            optimizer=torch.optim.SGD(policy.parameters(), lr=0.1),
        )
        trainer.set_control_grid(
            SimulationGrid(time_grid=torch.tensor([0.0], dtype=torch.float32))
        )

        summary = trainer.train(
            n_iterations=4,
            batch_size=8,
            val_batch_size=8,
            validate_every=1,
            early_stopping_patience=10,
            early_stopping_warmup=0,
            checkpoint_warmup_iterations=2,
            lr_patience=10,
            crn_refresh_freq=None,
            verbose=False,
        )

        self.assertEqual(summary.best_iteration, 2)
        self.assertEqual(policy.load_state_dict_calls, 1)

    def test_scheduler_warmup_and_reload_flag_support_transfer_adaptation(self) -> None:
        policy = LoadCountingPolicy(initial_value=0.0)
        trainer = HedgingTrainer(
            model=DummyOuterModel(),
            hedging_engine=DummyHedgingEngine(policy),
            risk_measure=ScheduledValidationRisk(
                policy=policy,
                training_target=10.0,
                validation_losses=[10.0, 9.0, 8.0, 8.2, 8.3],
            ),
            optimizer=torch.optim.SGD(policy.parameters(), lr=0.1),
        )
        trainer.set_control_grid(
            SimulationGrid(time_grid=torch.tensor([0.0], dtype=torch.float32))
        )

        summary = trainer.train(
            n_iterations=5,
            batch_size=8,
            val_batch_size=8,
            validate_every=1,
            early_stopping_patience=10,
            early_stopping_warmup=0,
            scheduler_warmup_iterations=2,
            checkpoint_warmup_iterations=2,
            lr_decay_factor=0.5,
            lr_patience=0,
            reload_best_checkpoint_on_lr_drop=False,
            crn_refresh_freq=None,
            verbose=False,
        )

        expected_learning_rates = [0.1, 0.1, 0.1, 0.1, 0.05]
        self.assertEqual(len(summary.learning_rates), len(expected_learning_rates))
        for observed, expected in zip(summary.learning_rates, expected_learning_rates):
            self.assertAlmostEqual(observed, expected, places=6)
        self.assertEqual(policy.load_state_dict_calls, 1)


if __name__ == "__main__":
    unittest.main()
