from __future__ import annotations

from torch import Tensor

from reshedge.execution.hedge_result import HedgeResult
from reshedge.risk.base import RiskMeasure


class MSERisk(RiskMeasure):
    """Mean squared hedging error."""

    def evaluate(self, hedge_result: HedgeResult) -> Tensor:
        return hedge_result.pnl.square().mean()
