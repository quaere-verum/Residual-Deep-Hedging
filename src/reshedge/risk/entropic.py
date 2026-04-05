from __future__ import annotations

import math

from torch import Tensor
import torch

from reshedge.execution.hedge_result import HedgeResult
from reshedge.risk.base import RiskMeasure


class EntropicRisk(RiskMeasure):
    """Entropic risk of terminal PnL: (1/lambda) log E[exp(-lambda * pnl)]."""

    def __init__(self, *, risk_aversion: float) -> None:
        super().__init__()
        if risk_aversion <= 0.0:
            raise ValueError("risk_aversion must be strictly positive.")
        self.register_buffer("risk_aversion", torch.tensor(risk_aversion, dtype=torch.float32))

    def evaluate(self, hedge_result: HedgeResult) -> Tensor:
        pnl = hedge_result.pnl.reshape(-1)
        if pnl.numel() == 0:
            raise ValueError("hedge_result.pnl must contain at least one sample.")

        risk_aversion = self.risk_aversion.to(device=pnl.device, dtype=pnl.dtype)
        scaled_losses = -risk_aversion * pnl
        return (torch.logsumexp(scaled_losses, dim=0) - math.log(pnl.numel())) / risk_aversion
