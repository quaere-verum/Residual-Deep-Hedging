from __future__ import annotations

import torch

from reshedge.products.base import Product
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class DownAndOutEuropeanPut(Product):
    """Discretely monitored down-and-out European put."""

    def __init__(
        self,
        *,
        maturity: float,
        strike: float,
        barrier: float,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if maturity <= 0.0:
            raise ValueError("maturity must be strictly positive.")
        if strike <= 0.0:
            raise ValueError("strike must be strictly positive.")
        if barrier <= 0.0:
            raise ValueError("barrier must be strictly positive.")
        if barrier >= strike:
            raise ValueError("barrier must be strictly below strike.")

        self.register_buffer("maturity", torch.tensor(maturity, dtype=dtype))
        self.register_buffer("strike", torch.tensor(strike, dtype=dtype))
        self.register_buffer("barrier", torch.tensor(barrier, dtype=dtype))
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

        path_to_maturity = simulated.spot[:, : self._maturity_index + 1]
        terminal_spot = path_to_maturity[:, -1]
        barrier_alive = path_to_maturity.amin(dim=1) > self.barrier
        intrinsic = torch.relu(self.strike - terminal_spot)
        return torch.where(barrier_alive, intrinsic, torch.zeros_like(intrinsic))

    def final_maturity(self) -> float:
        return float(self.maturity.item())
