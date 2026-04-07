from __future__ import annotations

import unittest

from omegaconf import OmegaConf
import pandas as pd

from experiments.down_and_out_put_seed_robustness import (
    _cfg_for_seed_and_objective,
    _config_from_hydra,
    _summarize_seed_results,
)


class TestDownAndOutSeedRobustnessConfig(unittest.TestCase):
    def test_config_parses_fixed_architecture_and_seeds(self) -> None:
        cfg = OmegaConf.create(
            {
                "objectives": ["mse"],
                "seeds": [42, 7],
                "architecture": [64, 64, 64, 64],
            }
        )

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.objectives, ("mse",))
        self.assertEqual(parsed.seeds, (42, 7))
        self.assertEqual(parsed.architecture, (64, 64, 64, 64))

    def test_cfg_for_seed_and_objective_sets_training_seed_and_architecture(self) -> None:
        cfg = OmegaConf.create(
            {
                "objectives": ["mse", "entropic"],
                "seeds": [42],
                "architecture": [64, 64],
                "architectures": [[32, 32]],
                "seed": 1,
                "objective": "mse",
                "hidden_sizes": [32, 32],
                "mlflow_run_name": None,
            }
        )

        seed_cfg = _cfg_for_seed_and_objective(
            cfg,
            seed=123,
            objective="entropic",
            architecture=(64, 64),
        )

        self.assertEqual(seed_cfg.seed, 123)
        self.assertEqual(seed_cfg.objective, "entropic")
        self.assertEqual(list(seed_cfg.hidden_sizes), [64, 64])
        self.assertEqual(list(seed_cfg.architectures[0]), [64, 64])


class TestDownAndOutSeedRobustnessAggregation(unittest.TestCase):
    def test_summary_aggregates_by_objective(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "objective": "mse",
                    "seed": 42,
                    "bs_risk": 1.0,
                    "deep_risk": 0.8,
                    "residual_risk": 0.7,
                    "residual_minus_deep_risk": -0.1,
                    "residual_beats_deep": 1.0,
                    "deep_turnover": 2.0,
                    "residual_turnover": 1.8,
                    "deep_cost": 0.2,
                    "residual_cost": 0.18,
                },
                {
                    "objective": "mse",
                    "seed": 7,
                    "bs_risk": 1.1,
                    "deep_risk": 0.75,
                    "residual_risk": 0.78,
                    "residual_minus_deep_risk": 0.03,
                    "residual_beats_deep": 0.0,
                    "deep_turnover": 2.2,
                    "residual_turnover": 1.9,
                    "deep_cost": 0.22,
                    "residual_cost": 0.19,
                },
            ]
        )

        summary = _summarize_seed_results(frame)

        self.assertEqual(int(summary["n_seeds"].iloc[0]), 2)
        self.assertAlmostEqual(float(summary["mean_residual_minus_deep_risk"].iloc[0]), -0.035)
        self.assertAlmostEqual(float(summary["residual_win_rate"].iloc[0]), 0.5)


if __name__ == "__main__":
    unittest.main()
