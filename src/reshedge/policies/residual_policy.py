from __future__ import annotations

from torch import Tensor

from reshedge.policies.base import HedgePolicy
from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.policies.deep_policy import _build_mlp
from reshedge.policies.features import StateFeatureBuilder
from reshedge.simulation.simulation_state import SimulationState


class ResidualPolicy(HedgePolicy):
    """Policy of the form benchmark_delta + learned residual."""

    def __init__(
        self,
        *,
        benchmark_policy: BSDeltaPolicy,
        feature_builder: StateFeatureBuilder,
        hidden_sizes: tuple[int, ...] = (32, 32),
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        self.benchmark_policy = benchmark_policy
        self.feature_builder = feature_builder
        self.residual_network = _build_mlp(
            input_dim=self.feature_builder.feature_dim(),
            hidden_sizes=hidden_sizes,
            zero_init_output=zero_init_output,
        )

    def residual_response(self, state: SimulationState) -> Tensor:
        return self.residual_network(self.feature_builder.build(state)).squeeze(-1)

    def forward(self, state: SimulationState) -> Tensor:
        benchmark = self.benchmark_policy(state)
        residual = self.residual_response(state)
        return benchmark + residual


class ImpliedResidualPolicy(HedgePolicy):
    """Adapter exposing a deep hedge as a residual relative to a benchmark."""

    def __init__(
        self,
        *,
        benchmark_policy: BSDeltaPolicy,
        deep_policy: HedgePolicy,
    ) -> None:
        super().__init__()
        feature_builder = getattr(deep_policy, "feature_builder", None)
        if not isinstance(feature_builder, StateFeatureBuilder):
            raise TypeError("deep_policy must expose a StateFeatureBuilder as feature_builder.")

        self.benchmark_policy = benchmark_policy
        self.deep_policy = deep_policy
        self.feature_builder = feature_builder

    def residual_response(self, state: SimulationState) -> Tensor:
        return self.benchmark_policy(state) - self.deep_policy(state)

    def forward(self, state: SimulationState) -> Tensor:
        return self.deep_policy(state)
