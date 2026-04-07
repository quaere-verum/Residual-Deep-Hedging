from __future__ import annotations

import unittest

import pandas as pd
import torch

from experiments import residual_mapping_analysis as residual_analysis
from experiments.down_and_out_residual_mapping_analysis import (
    _active_feature_names,
    _regime_mask,
    _regime_summary_table,
    _running_min_for_regime,
)
from reshedge.policies.features import StateFeatureBuilder


class TestBarrierResidualMappingFeatureHandling(unittest.TestCase):
    def test_feature_names_and_groups_include_barrier_alive(self) -> None:
        builder = StateFeatureBuilder(
            strike=100.0,
            maturity=0.25,
            include_log_moneyness=True,
            include_time_to_maturity=True,
            include_inventory=True,
            include_barrier_alive=True,
            volatility_feature="none",
            bs_observables=("implied_vol", "delta"),
        )

        feature_names = residual_analysis._feature_names(builder)
        feature_groups = residual_analysis._feature_group_specs(feature_names)

        self.assertIn("barrier_alive", feature_names)
        self.assertEqual(feature_groups["regime"], ["barrier_alive"])
        self.assertIn("barrier_alive", feature_groups["state"])

    def test_regime_specific_feature_names_drop_constant_alive_flag(self) -> None:
        feature_names = [
            "log_moneyness",
            "time_to_maturity",
            "inventory",
            "barrier_alive",
            "implied_vol",
            "bs_delta",
        ]

        self.assertIn("barrier_alive", _active_feature_names(feature_names, regime="all"))
        self.assertNotIn("barrier_alive", _active_feature_names(feature_names, regime="alive"))
        self.assertNotIn("barrier_alive", _active_feature_names(feature_names, regime="dead"))


class TestBarrierResidualMappingRegimes(unittest.TestCase):
    def test_regime_masks_and_summary_match_alive_flag(self) -> None:
        frame = pd.DataFrame(
            {
                "barrier_alive": [1.0, 0.0, 1.0, 0.0],
                "residual_correction": [0.2, -0.1, 0.05, 0.0],
                "trade_to_target": [0.1, -0.2, 0.1, 0.0],
                "inventory": [0.0, 0.5, -0.2, 0.3],
                "residual_delta": [0.3, -0.1, -0.2, 0.1],
                "bs_delta": [-0.4, 0.0, -0.2, 0.0],
                "consistency_gap": [0.0, 0.0, 0.0, 0.0],
            }
        )

        alive_mask = _regime_mask(frame, "alive")
        dead_mask = _regime_mask(frame, "dead")
        summary = _regime_summary_table(frame)

        self.assertEqual(int(alive_mask.sum()), 2)
        self.assertEqual(int(dead_mask.sum()), 2)
        self.assertAlmostEqual(
            float(summary.loc[summary["regime"] == "alive", "share"].iloc[0]),
            0.5,
        )
        self.assertAlmostEqual(
            float(summary.loc[summary["regime"] == "dead", "mean_abs_bs_delta"].iloc[0]),
            0.0,
        )

    def test_running_min_construction_is_consistent_with_regime(self) -> None:
        spot_grid = torch.tensor([92.0, 100.0, 110.0])

        alive_running_min, alive_flag = _running_min_for_regime(
            spot_grid=spot_grid,
            barrier=90.0,
            alive_state=True,
        )
        dead_running_min, dead_flag = _running_min_for_regime(
            spot_grid=spot_grid,
            barrier=90.0,
            alive_state=False,
        )

        self.assertTrue(bool(torch.all(alive_running_min > 90.0).item()))
        self.assertTrue(bool(torch.all(alive_flag).item()))
        self.assertTrue(bool(torch.all(dead_running_min < 90.0).item()))
        self.assertFalse(bool(torch.any(dead_flag).item()))


if __name__ == "__main__":
    unittest.main()
