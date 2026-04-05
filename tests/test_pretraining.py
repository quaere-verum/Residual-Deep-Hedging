from __future__ import annotations

import unittest

import torch

from reshedge.evaluation.benchmark import make_black_scholes_state_enricher
from reshedge.markets.gbm import GBMModel, GBMParameters
from reshedge.policies.deep_policy import DeepPolicy
from reshedge.policies.features import StateFeatureBuilder
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.training.pretraining import (
    StateSupervisedPretrainer,
    make_state_tensor_target,
    make_uniform_inventory_sampler,
)


class TestPretrainingUtilities(unittest.TestCase):
    def test_uniform_inventory_sampler_respects_bound(self) -> None:
        reference = torch.ones(4096, dtype=torch.float32)
        sampler = make_uniform_inventory_sampler(1.5)

        sampled = sampler(reference)

        self.assertEqual(sampled.shape, reference.shape)
        self.assertTrue(torch.all(sampled <= 1.5 + 1e-6))
        self.assertTrue(torch.all(sampled >= -1.5 - 1e-6))


class TestStateSupervisedPretrainer(unittest.TestCase):
    def test_pretrainer_learns_black_scholes_delta_mapping(self) -> None:
        torch.manual_seed(0)

        model = GBMModel(GBMParameters(s0=100.0, mu=0.0, sigma=0.2))
        control_grid = SimulationGrid(
            time_grid=torch.linspace(0.0, 1.0, 6, dtype=torch.float32)[:-1]
        )
        feature_builder = StateFeatureBuilder(
            strike=100.0,
            maturity=1.0,
            include_log_moneyness=True,
            include_time_to_maturity=True,
            include_inventory=False,
        )
        policy = DeepPolicy(
            feature_builder=feature_builder,
            hidden_sizes=(32, 32),
            position_limit=None,
        )
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        pricer = BlackScholesPricer(volatility=0.2, risk_free_rate=0.0)
        pretrainer = StateSupervisedPretrainer(
            model=model,
            policy=policy,
            optimizer=optimizer,
            target=make_state_tensor_target("bs_delta"),
            state_enricher=make_black_scholes_state_enricher(
                pricer=pricer,
                strike=100.0,
                maturity=1.0,
            ),
        )
        pretrainer.set_control_grid(control_grid)

        with torch.no_grad():
            baseline_simulation = model.simulate(batch_size=1024)
            baseline_loss = float(pretrainer.evaluate_loss(baseline_simulation).item())

        summary = pretrainer.train(
            n_iterations=40,
            batch_size=512,
            val_batch_size=1024,
            validate_every=2,
            early_stopping_patience=10,
            early_stopping_warmup=10,
            crn_refresh_freq=5,
            verbose=False,
        )

        with torch.no_grad():
            evaluation_simulation = model.simulate(batch_size=1024)
            final_loss = float(pretrainer.evaluate_loss(evaluation_simulation).item())

        self.assertGreater(len(summary.train_losses), 0)
        self.assertGreater(len(summary.val_losses), 0)
        self.assertGreaterEqual(summary.best_iteration, 0)
        self.assertLess(final_loss, baseline_loss * 0.35)


if __name__ == "__main__":
    unittest.main()
