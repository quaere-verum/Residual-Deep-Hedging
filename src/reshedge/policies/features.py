from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from reshedge.simulation.simulation_state import SimulationState

VolatilityFeature = Literal["none", "variance", "realized_vol"]
BSObservable = Literal["implied_vol", "price", "delta", "gamma", "vega"]


def _to_tensor_like(value: Tensor | float | int, *, reference: Tensor) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(device=reference.device, dtype=reference.dtype)
    return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)


def _broadcast_to_reference(value: Tensor | float | int, *, reference: Tensor) -> Tensor:
    tensor = _to_tensor_like(value, reference=reference)
    return torch.broadcast_tensors(tensor, reference)[0]


class StateFeatureBuilder(torch.nn.Module):
    """Builds a shared feature vector for time-conditioned hedge policies."""

    def __init__(
        self,
        *,
        strike: float,
        maturity: float,
        include_log_moneyness: bool = True,
        include_time_to_maturity: bool = True,
        include_inventory: bool = True,
        include_barrier_alive: bool = False,
        volatility_feature: VolatilityFeature = "none",
        bs_observables: tuple[BSObservable, ...] = (),
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if strike <= 0.0:
            raise ValueError("strike must be strictly positive.")
        if maturity <= 0.0:
            raise ValueError("maturity must be strictly positive.")
        if volatility_feature not in {"none", "variance", "realized_vol"}:
            raise ValueError(
                "volatility_feature must be one of {'none', 'variance', 'realized_vol'}."
            )
        allowed_bs_observables = {"implied_vol", "price", "delta", "gamma", "vega"}
        if any(observable not in allowed_bs_observables for observable in bs_observables):
            raise ValueError(
                "bs_observables entries must be drawn from "
                "{'implied_vol', 'price', 'delta', 'gamma', 'vega'}."
            )
        if len(set(bs_observables)) != len(bs_observables):
            raise ValueError("bs_observables cannot contain duplicates.")

        self.register_buffer("strike", torch.tensor(strike, dtype=dtype))
        self.register_buffer("maturity", torch.tensor(maturity, dtype=dtype))
        self.include_log_moneyness = include_log_moneyness
        self.include_time_to_maturity = include_time_to_maturity
        self.include_inventory = include_inventory
        self.include_barrier_alive = include_barrier_alive
        self.volatility_feature = volatility_feature
        self.bs_observables = bs_observables

    def feature_dim(self) -> int:
        return (
            int(self.include_log_moneyness)
            + int(self.include_time_to_maturity)
            + int(self.include_inventory)
            + int(self.include_barrier_alive)
            + int(self.volatility_feature != "none")
            + len(self.bs_observables)
        )

    def required_bs_observables(self) -> tuple[BSObservable, ...]:
        return self.bs_observables

    def time_to_maturity(self, state: SimulationState) -> Tensor:
        spot = self._require_spot(state)
        current_time = 0.0 if state.t is None else state.t
        current_time_tensor = _broadcast_to_reference(current_time, reference=spot)
        return (
            self.maturity.to(device=spot.device, dtype=spot.dtype) - current_time_tensor
        ).clamp_min(0.0)

    def build(self, state: SimulationState) -> Tensor:
        spot = self._require_spot(state)
        features: list[Tensor] = []

        if self.include_log_moneyness:
            strike = self.strike.to(device=spot.device, dtype=spot.dtype)
            features.append(torch.log(spot / strike).unsqueeze(-1))

        if self.include_time_to_maturity:
            features.append(self.time_to_maturity(state).unsqueeze(-1))

        if self.include_inventory:
            inventory = (
                torch.zeros_like(spot)
                if state.inventory is None
                else state.inventory.to(device=spot.device, dtype=spot.dtype)
            )
            features.append(inventory.unsqueeze(-1))

        if self.include_barrier_alive:
            if state.barrier_alive is None:
                raise RuntimeError(
                    "state.barrier_alive is required when include_barrier_alive=True."
                )
            barrier_alive = state.barrier_alive.to(device=spot.device, dtype=spot.dtype)
            features.append(barrier_alive.unsqueeze(-1))

        volatility_proxy = self.volatility_proxy(state)
        if volatility_proxy is not None:
            features.append(volatility_proxy.unsqueeze(-1))

        for observable in self.bs_observables:
            features.append(self._bs_observable(state, observable).unsqueeze(-1))

        if not features:
            raise RuntimeError("No features were configured for the policy.")

        return torch.cat(features, dim=-1)

    def volatility_proxy(self, state: SimulationState) -> Tensor | None:
        spot = self._require_spot(state)
        if self.volatility_feature == "none":
            return None
        if self.volatility_feature == "variance":
            if state.variance is None:
                raise RuntimeError(
                    "state.variance is required when volatility_feature='variance'."
                )
            variance = state.variance.to(device=spot.device, dtype=spot.dtype)
            return variance.clamp_min(0.0).sqrt()
        if state.log_return is None:
            raise RuntimeError(
                "state.log_return is required when volatility_feature='realized_vol'."
            )
        if state.t is None or state.t_prev is None:
            raise RuntimeError(
                "state.t and state.t_prev are required when volatility_feature='realized_vol'."
            )

        dt = _to_tensor_like(state.t, reference=spot) - _to_tensor_like(
            state.t_prev, reference=spot
        )
        dt = torch.broadcast_tensors(dt, spot)[0]
        dt = dt.clamp_min(torch.finfo(spot.dtype).eps)
        log_return = state.log_return.to(device=spot.device, dtype=spot.dtype)
        return log_return.abs() / dt.sqrt()

    def _bs_observable(self, state: SimulationState, observable: BSObservable) -> Tensor:
        spot = self._require_spot(state)
        field_name = {
            "implied_vol": "bs_implied_vol",
            "price": "bs_price",
            "delta": "bs_delta",
            "gamma": "bs_gamma",
            "vega": "bs_vega",
        }[observable]
        value = getattr(state, field_name)
        if value is None:
            raise RuntimeError(f"state.{field_name} is required when included as a feature.")
        return value.to(device=spot.device, dtype=spot.dtype)

    def _require_spot(self, state: SimulationState) -> Tensor:
        if state.spot is None:
            raise RuntimeError("state.spot is required to build policy features.")
        return state.spot
