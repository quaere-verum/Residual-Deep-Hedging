from __future__ import annotations

from dataclasses import replace

import torch

from reshedge.markets.base import OuterMarketModel
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.surfaces.base import QuotedSurfaceGenerator
from reshedge.surfaces.quoted_surface import LazyQuotedSurfacePath


class SurfaceAugmentedMarketModel(OuterMarketModel):
    """Wrap an outer market model and attach quoted surfaces to each simulated path."""

    def __init__(
        self,
        *,
        base_model: OuterMarketModel,
        surface_generator: QuotedSurfaceGenerator,
        lazy_surfaces: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.surface_generator = surface_generator
        self.lazy_surfaces = lazy_surfaces

    def bind(self, simulation_grid: SimulationGrid) -> None:
        self.base_model.bind(simulation_grid)
        self._simulation_grid = self.base_model.require_bound_grid()

    def simulate(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> SimulationResult:
        simulated = self.base_model.simulate(batch_size=batch_size, generator=generator)
        quoted_surface = (
            LazyQuotedSurfacePath(
                num_path_times=simulated.spot.shape[1],
                snapshot_loader=lambda index: self.surface_generator.snapshot_at_time(
                    simulated,
                    index,
                ),
            )
            if self.lazy_surfaces
            else self.surface_generator.generate(simulated)
        )
        return replace(
            simulated,
            quoted_surface=quoted_surface,
        )
