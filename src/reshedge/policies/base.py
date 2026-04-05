from __future__ import annotations

import abc

import torch
from torch import Tensor

from reshedge.simulation.simulation_state import SimulationState


class HedgePolicy(torch.nn.Module, abc.ABC):
    """Abstract policy that maps the current simulation state to a target hedge."""

    def __init__(self) -> None:
        super().__init__()

    @abc.abstractmethod
    def forward(self, state: SimulationState) -> Tensor:
        """Return the target inventory for each path in the batch."""
