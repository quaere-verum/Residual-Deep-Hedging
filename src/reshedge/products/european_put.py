from __future__ import annotations

import torch

from reshedge.products.base import Product
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class EuropeanPut(Product):
    """European put option with payoff max(K - S_T, 0)."""

    def __init__(
        self,
        *,
        maturity: float,
        strike: float,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if maturity <= 0.0:
            raise ValueError("maturity must be strictly positive.")
        if strike <= 0.0:
            raise ValueError("strike must be strictly positive.")

        self.register_buffer("maturity", torch.tensor(maturity, dtype=dtype))
        self.register_buffer("strike", torch.tensor(strike, dtype=dtype))
        self._maturity_index: int | None = None

    def get_timegrid(self) -> SimulationGrid:
        return SimulationGrid(time_grid=self.maturity.reshape(1))

    def bind(self, simulation_grid: SimulationGrid) -> None:
        self._simulation_grid = simulation_grid
        maturity_index = simulation_grid.find_times_in_grid(self.maturity.reshape(1))
        self._maturity_index = int(maturity_index.item())

    def compute_payoff(self, simulated: SimulationResult) -> torch.Tensor:
        if self._maturity_index is None:
            raise RuntimeError("Call bind(simulation_grid) before compute_payoff().")

        terminal_spot = simulated.spot[:, self._maturity_index]
        return torch.relu(self.strike - terminal_spot)

    def final_maturity(self) -> float:
        return float(self.maturity.item())
