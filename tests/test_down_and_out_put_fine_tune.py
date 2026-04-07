from __future__ import annotations

import unittest

from omegaconf import OmegaConf

from experiments.down_and_out_put_fine_tune import (
    _config_from_hydra,
    _override_run_config,
)
from experiments.european_put_mvp import ExperimentConfig


def _base_run_config() -> ExperimentConfig:
    return ExperimentConfig(
        seed=42,
        device="cuda",
        spot=100.0,
        strike=100.0,
        maturity=0.25,
        outer_mu=0.0,
        outer_v0=0.04,
        outer_kappa=1.5,
        outer_theta=0.04,
        outer_vol_of_vol=0.5,
        outer_rho=-0.7,
        market_kappa=1.8,
        market_theta=0.04,
        market_vol_of_vol=0.5,
        market_rho=-0.7,
        bs_reference_vol=0.2,
        risk_free_rate=0.0,
        transaction_cost_rate=0.001,
        max_abs_position=2.0,
        hidden_sizes=(64, 64),
        include_bs_greeks=False,
        deep_policy_architecture="shared",
        bs_observation_mode="constant_initial_implied_vol",
        deep_include_inventory=True,
        deep_include_implied_vol_feature=False,
        residual_include_inventory=True,
        residual_include_implied_vol_feature=False,
        deep_init_checkpoint_path=None,
        deep_pretraining_target="none",
        deep_pretraining_iterations=0,
        deep_pretraining_batch_size=None,
        deep_pretraining_val_batch_size=None,
        deep_pretraining_learning_rate=None,
        deep_pretraining_inventory_uniform_bound=0.0,
        train_iterations=1000,
        train_batch_size=4096,
        val_batch_size=16384,
        eval_batch_size=8192,
        learning_rate=1e-3,
        objective="mse",
        risk_aversion=1.0,
        validate_every=10,
        early_stopping_patience=12,
        early_stopping_min_delta=1e-4,
        early_stopping_warmup=60,
        post_pretraining_scheduler_warmup_iterations=50,
        post_pretraining_checkpoint_warmup_iterations=0,
        post_pretraining_reload_best_checkpoint_on_lr_drop=True,
        lr_decay_factor=0.5,
        lr_patience=6,
        min_learning_rate=1e-5,
        max_grad_norm=2.0,
        crn_refresh_freq=1,
        verbose=True,
        reevaluation_num_batches=12,
        reevaluation_batch_size=8192,
        reevaluation_seed_offset=20000,
        mlflow_experiment_name="barrier",
        mlflow_tracking_uri=None,
        mlflow_run_name="64x64",
        annual_hedge_frequency=252,
        n_hedge_dates=None,
        deep_volatility_feature="none",
        residual_volatility_feature="none",
    )


class TestDownAndOutFineTuneConfig(unittest.TestCase):
    def test_config_parses_selected_policies_and_lr(self) -> None:
        cfg = OmegaConf.create(
            {
                "source_run_dir": "outputs/example",
                "policies": ["residual"],
                "learning_rate": 2e-4,
                "train_iterations": 250,
            }
        )

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.policies, ("residual",))
        self.assertAlmostEqual(parsed.learning_rate, 2e-4)
        self.assertEqual(parsed.train_iterations, 250)

    def test_override_run_config_replaces_training_schedule_only(self) -> None:
        source_config = _base_run_config()
        cfg = OmegaConf.create(
            {
                "source_run_dir": "outputs/example",
                "learning_rate": 2e-4,
                "train_iterations": 250,
                "lr_patience": 3,
                "verbose": False,
            }
        )
        fine_tune_config = _config_from_hydra(cfg)

        updated = _override_run_config(
            source_config=source_config,
            fine_tune_config=fine_tune_config,
            device_name="cpu",
        )

        self.assertEqual(updated.device, "cpu")
        self.assertEqual(updated.train_iterations, 250)
        self.assertAlmostEqual(updated.learning_rate, 2e-4)
        self.assertEqual(updated.lr_patience, 3)
        self.assertFalse(updated.verbose)
        self.assertEqual(updated.hidden_sizes, source_config.hidden_sizes)
        self.assertEqual(updated.objective, source_config.objective)


if __name__ == "__main__":
    unittest.main()
