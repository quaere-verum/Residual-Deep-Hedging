from __future__ import annotations

import abc

import torch
from torch import Tensor

from reshedge.execution.hedge_result import HedgeResult


class RiskMeasure(torch.nn.Module, abc.ABC):
    """Abstract scalar risk functional applied to a hedge rollout."""

    def __init__(self) -> None:
        super().__init__()

    @abc.abstractmethod
    def evaluate(self, hedge_result: HedgeResult) -> Tensor:
        """Return a scalar risk objective to minimize."""
