from __future__ import annotations

import math
import unittest

import torch

from reshedge.execution.hedge_result import HedgeResult
from reshedge.risk.entropic import EntropicRisk
from reshedge.risk.mse import MSERisk


def _dummy_hedge_result(pnl: torch.Tensor) -> HedgeResult:
    zeros = torch.zeros((pnl.shape[0], 1), dtype=pnl.dtype, device=pnl.device)
    return HedgeResult(
        pnl=pnl,
        terminal_wealth=pnl,
        payoff=torch.zeros_like(pnl),
        inventory_path=zeros,
        trade_path=zeros,
        transaction_cost_path=zeros,
        wealth_path=zeros,
    )


class TestRiskMeasures(unittest.TestCase):
    def test_mse_risk_matches_manual_formula(self) -> None:
        pnl = torch.tensor([1.0, -2.0, 3.0])

        risk = MSERisk().evaluate(_dummy_hedge_result(pnl))

        expected = torch.tensor((1.0**2 + (-2.0) ** 2 + 3.0**2) / 3.0)
        torch.testing.assert_close(risk, expected)

    def test_entropic_risk_matches_manual_formula(self) -> None:
        pnl = torch.tensor([0.0, 1.0, -1.0])
        risk_aversion = 2.0

        risk = EntropicRisk(risk_aversion=risk_aversion).evaluate(
            _dummy_hedge_result(pnl)
        )

        expected = torch.tensor(
            math.log((math.exp(0.0) + math.exp(-2.0) + math.exp(2.0)) / 3.0)
            / risk_aversion
        )
        torch.testing.assert_close(risk, expected, atol=1e-6, rtol=0.0)

    def test_entropic_risk_rewards_shifted_up_pnl(self) -> None:
        base = torch.tensor([-1.0, 0.0, 1.0])
        shifted = base + 0.5
        measure = EntropicRisk(risk_aversion=1.0)

        base_risk = measure.evaluate(_dummy_hedge_result(base))
        shifted_risk = measure.evaluate(_dummy_hedge_result(shifted))

        self.assertLess(float(shifted_risk), float(base_risk))


if __name__ == "__main__":
    unittest.main()
