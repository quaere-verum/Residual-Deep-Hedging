from __future__ import annotations

import abc

import torch

from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class OuterMarketModel(torch.nn.Module, abc.ABC):
    """Abstract base class for batched outer-model path simulation."""

    def __init__(self) -> None:
        super().__init__()
        self._simulation_grid: SimulationGrid | None = None

    @abc.abstractmethod
    def bind(self, simulation_grid: SimulationGrid) -> None:
        """Attach a time grid to the simulator before sampling paths."""

    @abc.abstractmethod
    def simulate(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> SimulationResult:
        """Simulate a batch of paths on the bound grid."""

    def require_bound_grid(self) -> SimulationGrid:
        if self._simulation_grid is None:
            raise RuntimeError("Call bind(simulation_grid) before simulate().")
        return self._simulation_grid
