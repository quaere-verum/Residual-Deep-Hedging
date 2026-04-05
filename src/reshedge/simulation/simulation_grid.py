from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class SimulationGrid:
    """One-dimensional, strictly increasing observation times."""

    time_grid: Tensor

    def __post_init__(self) -> None:
        if self.time_grid.ndim != 1:
            raise ValueError("time_grid must be one-dimensional.")
        if self.time_grid.numel() < 1:
            raise ValueError("time_grid must contain at least one time.")
        if not torch.all(self.time_grid[1:] > self.time_grid[:-1]):
            raise ValueError("time_grid must be strictly increasing.")

    @property
    def dt(self) -> Tensor:
        return self.time_grid[1:] - self.time_grid[:-1]

    def num_times(self) -> int:
        return int(self.time_grid.numel())

    def merge(self, other: "SimulationGrid") -> "SimulationGrid":
        combined_grid = torch.cat((self.time_grid, other.time_grid))
        unique_sorted = torch.sort(torch.unique(combined_grid)).values
        return SimulationGrid(time_grid=unique_sorted)

    def find_times_in_grid(
        self,
        query_times: Tensor,
        *,
        atol: float = 1e-8,
        rtol: float = 1e-6,
    ) -> Tensor:
        if query_times.ndim != 1:
            raise ValueError("query_times must be one-dimensional.")

        indices = torch.searchsorted(self.time_grid, query_times)
        if torch.any(indices >= self.time_grid.numel()):
            missing = query_times[indices >= self.time_grid.numel()]
            raise ValueError(
                f"query_times lie beyond the simulation grid: {missing.tolist()}."
            )

        matched_times = self.time_grid[indices]
        matches = torch.isclose(
            matched_times,
            query_times,
            atol=atol,
            rtol=rtol,
        )
        if not torch.all(matches):
            missing = query_times[~matches]
            raise ValueError(
                f"query_times are not present in the simulation grid: {missing.tolist()}."
            )

        return indices
