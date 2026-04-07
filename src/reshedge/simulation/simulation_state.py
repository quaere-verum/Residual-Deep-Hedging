from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from reshedge.surfaces.quoted_surface import QuotedSurfaceSnapshot


@dataclass(slots=True)
class SimulationState:
    """Point-in-time state passed through the hedging engine."""

    spot: Tensor | None = None
    spot_previous: Tensor | None = None
    running_min_spot: Tensor | None = None
    variance: Tensor | None = None
    short_rate: Tensor | None = None
    inventory: Tensor | None = None
    log_return: Tensor | None = None
    hidden_state: Tensor | None = None
    barrier_alive: Tensor | None = None
    bs_implied_vol: Tensor | None = None
    bs_price: Tensor | None = None
    bs_delta: Tensor | None = None
    bs_gamma: Tensor | None = None
    bs_vega: Tensor | None = None
    quoted_surface: QuotedSurfaceSnapshot | None = None
    t_prev: float | None = None
    t: float | None = None
    t_next: float | None = None
