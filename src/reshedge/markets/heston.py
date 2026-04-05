from __future__ import annotations

from dataclasses import dataclass

import torch

from reshedge.markets.base import OuterMarketModel
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


@dataclass(frozen=True, slots=True)
class HestonSimulationParameters:
    s0: float
    v0: float
    mu: float
    kappa: float
    theta: float
    vol_of_vol: float
    rho: float

    def __post_init__(self) -> None:
        if self.s0 <= 0.0:
            raise ValueError("s0 must be strictly positive.")
        if self.v0 < 0.0:
            raise ValueError("v0 must be non-negative.")
        if self.kappa <= 0.0:
            raise ValueError("kappa must be strictly positive.")
        if self.theta < 0.0:
            raise ValueError("theta must be non-negative.")
        if self.vol_of_vol < 0.0:
            raise ValueError("vol_of_vol must be non-negative.")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1].")


class HestonModel(OuterMarketModel):
    """Full-truncation Euler simulator for Heston spot/variance dynamics."""

    def __init__(
        self,
        parameters: HestonSimulationParameters,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.register_buffer("s0", torch.tensor(parameters.s0, dtype=dtype))
        self.register_buffer("v0", torch.tensor(parameters.v0, dtype=dtype))
        self.register_buffer("mu", torch.tensor(parameters.mu, dtype=dtype))
        self.register_buffer("kappa", torch.tensor(parameters.kappa, dtype=dtype))
        self.register_buffer("theta", torch.tensor(parameters.theta, dtype=dtype))
        self.register_buffer(
            "vol_of_vol",
            torch.tensor(parameters.vol_of_vol, dtype=dtype),
        )
        self.register_buffer("rho", torch.tensor(parameters.rho, dtype=dtype))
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

        spot = torch.zeros((batch_size, num_steps + 1), device=device, dtype=dtype)
        log_spot = torch.zeros((batch_size, num_steps + 1), device=device, dtype=dtype)
        variance = torch.zeros((batch_size, num_steps + 1), device=device, dtype=dtype)
        log_returns = torch.zeros((batch_size, num_steps), device=device, dtype=dtype)

        spot[:, 0] = self.s0
        log_spot[:, 0] = self.s0.log()
        variance[:, 0] = self.v0

        noise_spot = torch.randn(
            (batch_size, num_steps),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        noise_var_independent = torch.randn(
            (batch_size, num_steps),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        noise_var = self.rho * noise_spot + torch.sqrt(1.0 - self.rho.square()) * noise_var_independent

        for step in range(num_steps):
            dt = self._dt[step]
            sqrt_dt = dt.sqrt()
            variance_prev = variance[:, step].clamp_min(0.0)
            variance_sqrt = variance_prev.sqrt()

            variance_increment = (
                self.kappa * (self.theta - variance_prev) * dt
                + self.vol_of_vol * variance_sqrt * sqrt_dt * noise_var[:, step]
            )
            variance[:, step + 1] = (variance[:, step] + variance_increment).clamp_min(0.0)

            log_increment = (
                (self.mu - 0.5 * variance_prev) * dt
                + variance_sqrt * sqrt_dt * noise_spot[:, step]
            )
            log_returns[:, step] = log_increment
            log_spot[:, step + 1] = log_spot[:, step] + log_increment
            spot[:, step + 1] = log_spot[:, step + 1].exp()

        return SimulationResult(
            spot=spot,
            log_spot=log_spot,
            log_returns=log_returns,
            variance=variance,
        )
