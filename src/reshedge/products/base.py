from __future__ import annotations

import abc

import torch
from torch import Tensor

from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class Product(torch.nn.Module, abc.ABC):
    """Abstract derivative contract defined on a simulation grid."""

    def __init__(self) -> None:
        super().__init__()
        self._simulation_grid: SimulationGrid | None = None

    @abc.abstractmethod
    def get_timegrid(self) -> SimulationGrid:
        """Return the product-specific event times that must be simulated."""

    @abc.abstractmethod
    def bind(self, simulation_grid: SimulationGrid) -> None:
        """Attach a master grid before evaluating payoffs."""

    @abc.abstractmethod
    def compute_payoff(self, simulated: SimulationResult) -> Tensor:
        """Return the terminal product payoff for each simulated path."""

    @abc.abstractmethod
    def final_maturity(self) -> float:
        """Return the final maturity as a Python float."""

    def require_bound_grid(self) -> SimulationGrid:
        if self._simulation_grid is None:
            raise RuntimeError("Call bind(simulation_grid) before compute_payoff().")
        return self._simulation_grid
