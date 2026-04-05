from __future__ import annotations

from dataclasses import dataclass

import torch

from reshedge.markets.base import OuterMarketModel
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


@dataclass(frozen=True, slots=True)
class GBMParameters:
    s0: float
    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if self.s0 <= 0.0:
            raise ValueError("s0 must be strictly positive.")
        if self.sigma < 0.0:
            raise ValueError("sigma must be non-negative.")


class GBMModel(OuterMarketModel):
    """Exact geometric Brownian motion simulator on an arbitrary time grid."""

    def __init__(
        self,
        parameters: GBMParameters,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.register_buffer("s0", torch.tensor(parameters.s0, dtype=dtype))
        self.register_buffer("mu", torch.tensor(parameters.mu, dtype=dtype))
        self.register_buffer("sigma", torch.tensor(parameters.sigma, dtype=dtype))
        self._dt: torch.Tensor | None = None

    def bind(self, simulation_grid: SimulationGrid) -> None:
        if not torch.isclose(
            simulation_grid.time_grid[0],
            torch.zeros((), dtype=simulation_grid.time_grid.dtype, device=simulation_grid.time_grid.device),
        ):
            raise ValueError("The simulation grid must start at time 0.0.")

        self._simulation_grid = simulation_grid
        self._dt = simulation_grid.dt.to(device=self.s0.device, dtype=self.s0.dtype)

    def simulate(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> SimulationResult:
        if batch_size <= 0:
            raise ValueError("batch_size must be strictly positive.")
        if self._dt is None:
            raise RuntimeError("Call bind(simulation_grid) before simulate().")

        num_steps = int(self._dt.numel())
        dtype = self.s0.dtype
        device = self.s0.device

        noise = torch.randn(
            (batch_size, num_steps),
            generator=generator,
            device=device,
            dtype=dtype,
        )

        diffusion_scale = self.sigma * self._dt.sqrt()
        drift = (self.mu - 0.5 * self.sigma.square()) * self._dt
        log_returns = drift.unsqueeze(0) + diffusion_scale.unsqueeze(0) * noise

        initial_log_spot = self.s0.log().expand(batch_size, 1)
        cumulative_log_returns = torch.cumsum(log_returns, dim=1)
        log_spot = torch.cat(
            (initial_log_spot, initial_log_spot + cumulative_log_returns),
            dim=1,
        )
        future_spot = (initial_log_spot + cumulative_log_returns).exp()
        spot = torch.cat((self.s0.expand(batch_size, 1), future_spot), dim=1)

        variance = self.sigma.square().expand(batch_size, num_steps + 1)
        return SimulationResult(
            spot=spot,
            log_spot=log_spot,
            log_returns=log_returns,
            variance=variance,
        )
