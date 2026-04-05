from __future__ import annotations

import torch
from torch import Tensor


def apply_position_limit(
    *,
    target_inventory: Tensor,
    max_abs_position: Tensor | float | None,
) -> Tensor:
    """Clamp target inventory to a symmetric hard position limit."""

    if max_abs_position is None:
        return target_inventory

    limit_tensor = torch.as_tensor(
        max_abs_position,
        device=target_inventory.device,
        dtype=target_inventory.dtype,
    )
    if torch.any(limit_tensor <= 0.0):
        raise ValueError("max_abs_position must be strictly positive when provided.")

    return torch.clamp(target_inventory, min=-limit_tensor, max=limit_tensor)
