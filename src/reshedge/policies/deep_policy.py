from __future__ import annotations

import torch
from torch import Tensor

from reshedge.policies.base import HedgePolicy
from reshedge.policies.features import StateFeatureBuilder
from reshedge.simulation.simulation_state import SimulationState


def _build_mlp(
    *,
    input_dim: int,
    hidden_sizes: tuple[int, ...],
    activation: type[torch.nn.Module] = torch.nn.SiLU,
    zero_init_output: bool = False,
) -> torch.nn.Sequential:
    layers: list[torch.nn.Module] = []
    in_features = input_dim
    for hidden_size in hidden_sizes:
        layers.append(torch.nn.Linear(in_features, hidden_size))
        layers.append(activation())
        in_features = hidden_size

    output_layer = torch.nn.Linear(in_features, 1)
    if zero_init_output:
        torch.nn.init.zeros_(output_layer.weight)
        torch.nn.init.zeros_(output_layer.bias)
    layers.append(output_layer)
    return torch.nn.Sequential(*layers)


class DeepPolicy(HedgePolicy):
    """Shared MLP hedge policy driven by state features."""

    def __init__(
        self,
        *,
        feature_builder: StateFeatureBuilder,
        hidden_sizes: tuple[int, ...] = (32, 32),
        position_limit: float | None = None,
    ) -> None:
        super().__init__()
        if position_limit is not None and position_limit <= 0.0:
            raise ValueError("position_limit must be strictly positive when provided.")

        self.feature_builder = feature_builder
        self.position_limit = position_limit
        self.network = _build_mlp(
            input_dim=self.feature_builder.feature_dim(),
            hidden_sizes=hidden_sizes,
        )

    def forward(self, state: SimulationState) -> Tensor:
        features = self.feature_builder.build(state)
        hedge = self.network(features).squeeze(-1)
        if self.position_limit is not None:
            hedge = self.position_limit * torch.tanh(hedge)
        return hedge


class TimeIndexedDeepPolicy(HedgePolicy):
    """One MLP per hedge date, selected by the current decision time."""

    def __init__(
        self,
        *,
        feature_builder: StateFeatureBuilder,
        decision_times: Tensor,
        hidden_sizes: tuple[int, ...] = (32, 32),
        position_limit: float | None = None,
    ) -> None:
        super().__init__()
        if decision_times.ndim != 1 or decision_times.numel() == 0:
            raise ValueError("decision_times must be a non-empty one-dimensional tensor.")
        if position_limit is not None and position_limit <= 0.0:
            raise ValueError("position_limit must be strictly positive when provided.")

        self.feature_builder = feature_builder
        self.position_limit = position_limit
        self.register_buffer("decision_times", decision_times.detach().clone())
        self.networks = torch.nn.ModuleList(
            [
                _build_mlp(
                    input_dim=self.feature_builder.feature_dim(),
                    hidden_sizes=hidden_sizes,
                )
                for _ in range(int(decision_times.numel()))
            ]
        )

    def forward(self, state: SimulationState) -> Tensor:
        if state.t is None:
            raise RuntimeError("state.t is required for TimeIndexedDeepPolicy.")
        time_index = self._resolve_time_index(state.t)
        features = self.feature_builder.build(state)
        hedge = self.networks[time_index](features).squeeze(-1)
        if self.position_limit is not None:
            hedge = self.position_limit * torch.tanh(hedge)
        return hedge

    def _resolve_time_index(self, current_time: float) -> int:
        current_time_tensor = torch.tensor(
            current_time,
            device=self.decision_times.device,
            dtype=self.decision_times.dtype,
        )
        matches = torch.isclose(
            self.decision_times,
            current_time_tensor,
            atol=1e-8,
            rtol=1e-6,
        )
        if not torch.any(matches):
            raise ValueError(
                f"state.t={current_time} is not present in the configured decision_times."
            )
        return int(torch.nonzero(matches, as_tuple=False)[0].item())
