from __future__ import annotations

import abc

import torch
from torch import Tensor


class InnerPricer(torch.nn.Module, abc.ABC):
    """Abstract pricing interface used to build benchmark hedge signals."""

    def __init__(self) -> None:
        super().__init__()

    @abc.abstractmethod
    def european_put_price(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        """Return vectorized European put prices."""

    @abc.abstractmethod
    def european_put_delta(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        """Return vectorized European put deltas."""

    @abc.abstractmethod
    def european_put_gamma(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        """Return vectorized European put gammas."""

    @abc.abstractmethod
    def european_put_vega(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        """Return vectorized European put vegas."""
