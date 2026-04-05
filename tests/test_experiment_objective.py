from __future__ import annotations

import unittest

import torch
from omegaconf import OmegaConf

from experiments.european_put_mvp import (
    _config_from_hydra,
    _make_risk_measure,
    _training_kwargs,
)
from reshedge.risk.entropic import EntropicRisk
from reshedge.risk.mse import MSERisk


def _base_hydra_config(*, objective: str) -> dict[str, object]:
    return {
        "seed": 42,
        "device": "cpu",
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "outer_mu": 0.0,
        "outer_v0": 0.04,
        "outer_kappa": 1.5,
        "outer_theta": 0.04,
        "outer_vol_of_vol": 0.5,
        "outer_rho": -0.7,
        "market_kappa": 1.8,
        "market_theta": 0.04,
        "market_vol_of_vol": 0.5,
        "market_rho": -0.7,
        "bs_reference_vol": 0.2,
        "risk_free_rate": 0.0,
        "transaction_cost_rate": 0.001,
        "max_abs_position": 2.0,
        "annual_hedge_frequency": 52,
        "bs_observation_mode": "market_implied",
        "hidden_sizes": [64, 64],
        "include_bs_greeks": False,
        "deep_policy_architecture": "shared",
        "deep_include_inventory": True,
        "deep_include_implied_vol_feature": False,
        "residual_include_inventory": True,
        "residual_include_implied_vol_feature": False,
        "deep_init_checkpoint_path": None,
        "deep_volatility_feature": "none",
        "residual_volatility_feature": "none",
        "deep_pretraining_target": "none",
        "deep_pretraining_iterations": 0,
        "deep_pretraining_batch_size": None,
        "deep_pretraining_val_batch_size": None,
        "deep_pretraining_learning_rate": None,
        "deep_pretraining_inventory_uniform_bound": 0.0,
        "train_iterations": 10,
        "train_batch_size": 128,
        "val_batch_size": 256,
        "eval_batch_size": 512,
        "learning_rate": 1e-3,
        "objective": objective,
        "risk_aversion": 1.0,
        "validate_every": 2,
        "early_stopping_patience": 3,
        "early_stopping_min_delta": 1e-3,
        "early_stopping_warmup": 2,
        "post_pretraining_scheduler_warmup_iterations": 0,
        "post_pretraining_checkpoint_warmup_iterations": 0,
        "post_pretraining_reload_best_checkpoint_on_lr_drop": True,
        "lr_decay_factor": 0.5,
        "lr_patience": 2,
        "min_learning_rate": 1e-5,
        "max_grad_norm": 2.0,
        "crn_refresh_freq": 4,
        "verbose": False,
        "reevaluation_num_batches": 1,
        "reevaluation_batch_size": 256,
        "reevaluation_seed_offset": 20000,
        "mlflow_experiment_name": "test",
        "mlflow_tracking_uri": None,
        "mlflow_run_name": None,
    }


class TestExperimentObjectiveConfig(unittest.TestCase):
    def test_config_parses_entropic_objective(self) -> None:
        cfg = OmegaConf.create(_base_hydra_config(objective="entropic"))

        parsed = _config_from_hydra(cfg)
        measure = _make_risk_measure(parsed, device=torch.device("cpu"))

        self.assertEqual(parsed.objective, "entropic")
        self.assertIsInstance(measure, EntropicRisk)

    def test_config_parses_mse_objective(self) -> None:
        cfg = OmegaConf.create(_base_hydra_config(objective="mse"))

        parsed = _config_from_hydra(cfg)
        measure = _make_risk_measure(parsed, device=torch.device("cpu"))

        self.assertEqual(parsed.objective, "mse")
        self.assertIsInstance(measure, MSERisk)

    def test_config_rejects_unknown_objective(self) -> None:
        cfg = OmegaConf.create(_base_hydra_config(objective="not_valid"))

        with self.assertRaisesRegex(ValueError, "objective must be one of"):
            _config_from_hydra(cfg)

    def test_config_parses_policy_specific_volatility_features(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["deep_volatility_feature"] = "variance"
        payload["residual_volatility_feature"] = "realized_vol"
        cfg = OmegaConf.create(payload)

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.deep_volatility_feature, "variance")
        self.assertEqual(parsed.residual_volatility_feature, "realized_vol")

    def test_config_parses_constant_initial_implied_vol_observation_mode(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["bs_observation_mode"] = "constant_initial_implied_vol"
        cfg = OmegaConf.create(payload)

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.bs_observation_mode, "constant_initial_implied_vol")

    def test_config_rejects_unknown_bs_observation_mode(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["bs_observation_mode"] = "not_valid"
        cfg = OmegaConf.create(payload)

        with self.assertRaisesRegex(
            ValueError,
            "bs_observation_mode must be one of",
        ):
            _config_from_hydra(cfg)

    def test_config_resolves_hedge_dates_from_annual_frequency(self) -> None:
        cfg = OmegaConf.create(_base_hydra_config(objective="mse"))

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.annual_hedge_frequency, 52)
        self.assertEqual(parsed.resolved_n_hedge_dates, 52)

    def test_config_supports_legacy_n_hedge_dates(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload.pop("annual_hedge_frequency")
        payload["n_hedge_dates"] = 21
        cfg = OmegaConf.create(payload)

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.n_hedge_dates, 21)
        self.assertEqual(parsed.resolved_n_hedge_dates, 21)

    def test_config_rejects_unknown_policy_specific_volatility_feature(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["deep_volatility_feature"] = "not_valid"
        cfg = OmegaConf.create(payload)

        with self.assertRaisesRegex(
            ValueError,
            "deep_volatility_feature must be one of",
        ):
            _config_from_hydra(cfg)

    def test_config_parses_deep_pretraining_settings(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["deep_policy_architecture"] = "time_indexed"
        payload["deep_include_inventory"] = False
        payload["deep_include_implied_vol_feature"] = True
        payload["deep_pretraining_target"] = "bs_delta"
        payload["deep_pretraining_iterations"] = 12
        payload["deep_pretraining_batch_size"] = 64
        payload["deep_pretraining_val_batch_size"] = 96
        payload["deep_pretraining_learning_rate"] = 5e-4
        payload["deep_pretraining_inventory_uniform_bound"] = 1.5
        cfg = OmegaConf.create(payload)

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.deep_policy_architecture, "time_indexed")
        self.assertFalse(parsed.deep_include_inventory)
        self.assertTrue(parsed.deep_include_implied_vol_feature)
        self.assertEqual(parsed.deep_pretraining_target, "bs_delta")
        self.assertEqual(parsed.deep_pretraining_iterations, 12)
        self.assertEqual(parsed.deep_pretraining_batch_size, 64)
        self.assertEqual(parsed.deep_pretraining_val_batch_size, 96)
        self.assertEqual(parsed.deep_pretraining_learning_rate, 5e-4)
        self.assertEqual(parsed.deep_pretraining_inventory_uniform_bound, 1.5)

    def test_config_parses_post_pretraining_schedule_settings(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["post_pretraining_scheduler_warmup_iterations"] = 60
        payload["post_pretraining_checkpoint_warmup_iterations"] = 40
        payload["post_pretraining_reload_best_checkpoint_on_lr_drop"] = False
        cfg = OmegaConf.create(payload)

        parsed = _config_from_hydra(cfg)
        training_kwargs = _training_kwargs(
            parsed,
            use_post_pretraining_schedule=True,
        )

        self.assertEqual(parsed.post_pretraining_scheduler_warmup_iterations, 60)
        self.assertEqual(parsed.post_pretraining_checkpoint_warmup_iterations, 40)
        self.assertFalse(parsed.post_pretraining_reload_best_checkpoint_on_lr_drop)
        self.assertEqual(training_kwargs["scheduler_warmup_iterations"], 60)
        self.assertEqual(training_kwargs["checkpoint_warmup_iterations"], 40)
        self.assertEqual(training_kwargs["early_stopping_warmup"], 60)
        self.assertFalse(training_kwargs["reload_best_checkpoint_on_lr_drop"])

    def test_config_rejects_unknown_deep_pretraining_target(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["deep_pretraining_target"] = "not_valid"
        cfg = OmegaConf.create(payload)

        with self.assertRaisesRegex(
            ValueError,
            "deep_pretraining_target must be one of",
        ):
            _config_from_hydra(cfg)

    def test_config_rejects_unknown_deep_policy_architecture(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["deep_policy_architecture"] = "not_valid"
        cfg = OmegaConf.create(payload)

        with self.assertRaisesRegex(
            ValueError,
            "deep_policy_architecture must be one of",
        ):
            _config_from_hydra(cfg)

    def test_config_rejects_negative_post_pretraining_warmups(self) -> None:
        payload = _base_hydra_config(objective="mse")
        payload["post_pretraining_scheduler_warmup_iterations"] = -1
        cfg = OmegaConf.create(payload)

        with self.assertRaisesRegex(
            ValueError,
            "post_pretraining_scheduler_warmup_iterations must be non-negative",
        ):
            _config_from_hydra(cfg)


if __name__ == "__main__":
    unittest.main()
