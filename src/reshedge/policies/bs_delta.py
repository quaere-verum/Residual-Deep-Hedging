from __future__ import annotations

from torch import Tensor

from reshedge.policies.base import HedgePolicy
from reshedge.simulation.simulation_state import SimulationState


class BSDeltaPolicy(HedgePolicy):
    """Benchmark hedge policy that reads the calibrated BS delta from state."""

    def forward(self, state: SimulationState) -> Tensor:
        if state.bs_delta is None:
            raise RuntimeError("state.bs_delta is required for BSDeltaPolicy.")
        return state.bs_delta
