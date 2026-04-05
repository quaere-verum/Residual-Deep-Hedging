from __future__ import annotations

import torch
from torch import Tensor


def proportional_transaction_cost(
    *,
    spot: Tensor,
    trade: Tensor,
    rate: Tensor | float,
) -> Tensor:
    """Return proportional transaction costs rate * spot * abs(trade)."""

    rate_tensor = torch.as_tensor(rate, device=spot.device, dtype=spot.dtype)
    if torch.any(rate_tensor < 0.0):
        raise ValueError("Transaction cost rate must be non-negative.")
    return rate_tensor * spot * trade.abs()
