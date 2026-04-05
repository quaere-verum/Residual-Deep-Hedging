from __future__ import annotations

import torch
from torch import Tensor

from reshedge.surfaces.quoted_surface import QuotedSurfaceSnapshot


def interpolate_surface_total_variance(
    *,
    surface: QuotedSurfaceSnapshot,
    spot: Tensor,
    strike: Tensor | float,
    time_to_maturity: Tensor | float,
) -> Tensor:
    """Interpolate total variance across strike and maturity on a quoted surface."""

    strike_tensor = torch.as_tensor(strike, device=spot.device, dtype=spot.dtype)
    target_tau = torch.as_tensor(
        time_to_maturity,
        device=spot.device,
        dtype=spot.dtype,
    )
    spot_tensor, strike_tensor, target_tau = torch.broadcast_tensors(
        spot,
        strike_tensor,
        target_tau,
    )

    target_total_variance = torch.zeros_like(spot_tensor)
    active = target_tau > 0.0
    if not torch.any(active):
        return target_total_variance

    log_moneyness_target = torch.log(strike_tensor / spot_tensor)

    total_variance = surface.total_variance.to(device=spot.device, dtype=spot.dtype)
    if (
        surface.sorted_log_moneyness is not None
        and surface.sorted_total_variance is not None
    ):
        sorted_log_moneyness = surface.sorted_log_moneyness.to(
            device=spot.device,
            dtype=spot.dtype,
        )
        sorted_total_variance = surface.sorted_total_variance.to(
            device=spot.device,
            dtype=spot.dtype,
        )
    else:
        strikes = surface.strikes.to(device=spot.device, dtype=spot.dtype)
        log_moneyness_nodes = torch.log(strikes / spot_tensor.unsqueeze(-1).unsqueeze(-1))
        sorted_log_moneyness, order = torch.sort(log_moneyness_nodes, dim=-1)
        sorted_total_variance = torch.gather(total_variance, dim=-1, index=order)
    target_log_moneyness = log_moneyness_target.unsqueeze(-1).expand(
        -1,
        surface.definition.num_tenors(),
    ).unsqueeze(-1)

    local_total_variance = _interp_last_dim(
        x=sorted_log_moneyness,
        y=sorted_total_variance,
        target=target_log_moneyness,
    ).squeeze(-1)

    tenor_nodes = surface.definition.tenors.to(device=spot.device, dtype=spot.dtype)
    target_total_variance[active] = _interp_last_dim(
        x=tenor_nodes.reshape(1, -1).expand(active.sum(), -1),
        y=local_total_variance[active],
        target=target_tau[active].unsqueeze(-1),
    ).squeeze(-1)
    return target_total_variance.clamp_min(0.0)


def interpolate_surface_implied_volatility(
    *,
    surface: QuotedSurfaceSnapshot,
    spot: Tensor,
    strike: Tensor | float,
    time_to_maturity: Tensor | float,
) -> Tensor:
    """Interpolate implied volatility via total variance interpolation."""

    strike_tensor = torch.as_tensor(strike, device=spot.device, dtype=spot.dtype)
    target_tau = torch.as_tensor(
        time_to_maturity,
        device=spot.device,
        dtype=spot.dtype,
    )
    spot_tensor, strike_tensor, target_tau = torch.broadcast_tensors(
        spot,
        strike_tensor,
        target_tau,
    )
    total_variance = interpolate_surface_total_variance(
        surface=surface,
        spot=spot_tensor,
        strike=strike_tensor,
        time_to_maturity=target_tau,
    )
    implied_vol = torch.zeros_like(total_variance)
    active = target_tau > 0.0
    implied_vol[active] = torch.sqrt(total_variance[active] / target_tau[active])
    return implied_vol


def _interp_last_dim(*, x: Tensor, y: Tensor, target: Tensor) -> Tensor:
    """Piecewise-linear interpolation along the last dimension with clamped ends."""

    if x.shape != y.shape:
        raise ValueError("x and y must have matching shapes.")
    if target.shape != x.shape[:-1] + (1,):
        raise ValueError("target must have the same leading shape as x plus a singleton last dim.")

    target_clamped = target.clamp(min=x[..., :1], max=x[..., -1:])
    right_index = (x < target_clamped).sum(dim=-1).clamp(min=1, max=x.shape[-1] - 1)
    left_index = right_index - 1

    x_left = torch.gather(x, dim=-1, index=left_index.unsqueeze(-1))
    x_right = torch.gather(x, dim=-1, index=right_index.unsqueeze(-1))
    y_left = torch.gather(y, dim=-1, index=left_index.unsqueeze(-1))
    y_right = torch.gather(y, dim=-1, index=right_index.unsqueeze(-1))

    denominator = (x_right - x_left).clamp_min(torch.finfo(x.dtype).eps)
    weight = (target_clamped - x_left) / denominator
    return y_left + weight * (y_right - y_left)
