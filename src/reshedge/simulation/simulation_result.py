from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from reshedge.surfaces.quoted_surface import BaseQuotedSurfacePath


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Tensor outputs from an outer market simulation."""

    spot: Tensor
    log_spot: Tensor | None = None
    log_returns: Tensor | None = None
    variance: Tensor | None = None
    short_rate: Tensor | None = None
    quoted_surface: BaseQuotedSurfacePath | None = None
