from __future__ import annotations

import abc
from typing import TYPE_CHECKING

import torch

from reshedge.surfaces.quoted_surface import BaseQuotedSurfacePath, QuotedSurfaceSnapshot

if TYPE_CHECKING:
    from reshedge.simulation.simulation_result import SimulationResult


class QuotedSurfaceGenerator(torch.nn.Module, abc.ABC):
    """Generate rolling option surface quotes from simulated market state paths."""

    def __init__(self) -> None:
        super().__init__()

    @abc.abstractmethod
    def generate(self, simulated: SimulationResult) -> BaseQuotedSurfacePath:
        """Return pathwise surface quotes aligned to ``simulated``."""

    @abc.abstractmethod
    def snapshot_at_time(
        self,
        simulated: SimulationResult,
        index: int,
    ) -> QuotedSurfaceSnapshot:
        """Return a single pathwise surface slice aligned to ``simulated``."""
