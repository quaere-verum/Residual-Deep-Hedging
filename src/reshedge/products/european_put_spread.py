from __future__ import annotations

import torch

from reshedge.products.base import Product
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class EuropeanPutSpread(Product):
    """European put spread with payoff (K_hi - S_T)^+ - (K_lo - S_T)^+."""

    def __init__(
        self,
        *,
        maturity: float,
        lower_strike: float,
        upper_strike: float,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if maturity <= 0.0:
            raise ValueError("maturity must be strictly positive.")
        if lower_strike <= 0.0 or upper_strike <= 0.0:
            raise ValueError("strikes must be strictly positive.")
        if upper_strike <= lower_strike:
            raise ValueError("upper_strike must be strictly greater than lower_strike.")

        self.register_buffer("maturity", torch.tensor(maturity, dtype=dtype))
        self.register_buffer("lower_strike", torch.tensor(lower_strike, dtype=dtype))
        self.register_buffer("upper_strike", torch.tensor(upper_strike, dtype=dtype))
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
        long_put = torch.relu(self.upper_strike - terminal_spot)
        short_put = torch.relu(self.lower_strike - terminal_spot)
        return long_put - short_put

    def final_maturity(self) -> float:
        return float(self.maturity.item())
