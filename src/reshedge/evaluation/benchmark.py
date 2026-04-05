from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

from reshedge.evaluation.metrics import HedgeMetrics, summarize_hedge_result
from reshedge.execution.hedging_engine import HedgingEngine, StateEnricher
from reshedge.markets.base import OuterMarketModel
from reshedge.policies.base import HedgePolicy
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer
from reshedge.risk.base import RiskMeasure
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.simulation.simulation_state import SimulationState
from reshedge.surfaces.interpolation import interpolate_surface_implied_volatility
from reshedge.training.pretraining import PretrainingSummary
from reshedge.training.trainer import HedgingTrainer, TrainingSummary


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    metrics: HedgeMetrics
    training_summary: TrainingSummary | None = None
    pretraining_summary: PretrainingSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"metrics": self.metrics.to_dict()}
        payload["training_summary"] = (
            None if self.training_summary is None else asdict(self.training_summary)
        )
        payload["pretraining_summary"] = (
            None if self.pretraining_summary is None else asdict(self.pretraining_summary)
        )
        return payload


class ConstantHedgePolicy(HedgePolicy):
    """Policy that holds a constant inventory across all hedge dates."""

    def __init__(self, target_inventory: float) -> None:
        super().__init__()
        self.register_buffer(
            "target_inventory",
            torch.tensor(target_inventory, dtype=torch.float32),
        )

    def forward(self, state: SimulationState) -> torch.Tensor:
        if state.spot is None:
            raise RuntimeError("state.spot is required for ConstantHedgePolicy.")
        return self.target_inventory.to(
            device=state.spot.device,
            dtype=state.spot.dtype,
        ).expand_as(state.spot)


def _broadcast_time_like(
    value: float | torch.Tensor,
    *,
    reference: torch.Tensor,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    return torch.broadcast_tensors(tensor, reference)[0]


BSMarketObservable = Literal["implied_vol", "price", "delta", "gamma", "vega"]
MARKET_IMPLIED_VOL_MAX_ITERATIONS = 32


def make_black_scholes_state_enricher(
    *,
    pricer: BlackScholesPricer,
    strike: float,
    maturity: float,
    use_state_variance: bool = False,
    constant_volatility: float | None = None,
    required_observables: tuple[BSMarketObservable, ...] = (
        "implied_vol",
        "price",
        "delta",
        "gamma",
        "vega",
    ),
) -> StateEnricher:
    """Populate BS observables on the simulation state before policy evaluation."""

    allowed_observables = {"implied_vol", "price", "delta", "gamma", "vega"}
    if any(observable not in allowed_observables for observable in required_observables):
        raise ValueError(
            "required_observables entries must be drawn from "
            "{'implied_vol', 'price', 'delta', 'gamma', 'vega'}."
        )
    if len(set(required_observables)) != len(required_observables):
        raise ValueError("required_observables cannot contain duplicates.")
    if use_state_variance and constant_volatility is not None:
        raise ValueError(
            "use_state_variance and constant_volatility cannot be set simultaneously."
        )

    def enrich(state: SimulationState) -> SimulationState:
        if not required_observables:
            return state
        if state.spot is None:
            raise RuntimeError("state.spot is required for BS state enrichment.")

        current_time = 0.0 if state.t is None else state.t
        tau = (
            _broadcast_time_like(maturity, reference=state.spot)
            - _broadcast_time_like(current_time, reference=state.spot)
        ).clamp_min(0.0)

        volatility: torch.Tensor | float | None = None
        if constant_volatility is not None:
            volatility = constant_volatility
        elif use_state_variance:
            if state.variance is None:
                raise RuntimeError(
                    "state.variance is required when use_state_variance=True."
                )
            volatility = state.variance.to(
                device=state.spot.device,
                dtype=state.spot.dtype,
            ).clamp_min(0.0).sqrt()

        observables = pricer.european_put_observables(
            spot=state.spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=volatility,
        )
        if "implied_vol" in required_observables:
            state.bs_implied_vol = observables.implied_vol
        if "price" in required_observables:
            state.bs_price = observables.price
        if "delta" in required_observables:
            state.bs_delta = observables.delta
        if "gamma" in required_observables:
            state.bs_gamma = observables.gamma
        if "vega" in required_observables:
            state.bs_vega = observables.vega
        return state

    return enrich


def make_surface_interpolated_black_scholes_state_enricher(
    *,
    pricer: BlackScholesPricer,
    strike: float,
    maturity: float,
) -> StateEnricher:
    """Populate BS observables using a quoted surface and total-variance interpolation."""

    def enrich(state: SimulationState) -> SimulationState:
        if state.spot is None:
            raise RuntimeError("state.spot is required for BS state enrichment.")
        if state.quoted_surface is None:
            raise RuntimeError(
                "state.quoted_surface is required for surface-based BS state enrichment."
            )

        current_time = 0.0 if state.t is None else state.t
        tau = (
            _broadcast_time_like(maturity, reference=state.spot)
            - _broadcast_time_like(current_time, reference=state.spot)
        ).clamp_min(0.0)
        implied_vol = interpolate_surface_implied_volatility(
            surface=state.quoted_surface,
            spot=state.spot,
            strike=strike,
            time_to_maturity=tau,
        )
        observables = pricer.european_put_observables(
            spot=state.spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=implied_vol,
        )
        state.bs_implied_vol = observables.implied_vol
        state.bs_price = observables.price
        state.bs_delta = observables.delta
        state.bs_gamma = observables.gamma
        state.bs_vega = observables.vega
        return state

    return enrich


def make_heston_market_implied_black_scholes_state_enricher(
    *,
    bs_pricer: BlackScholesPricer,
    market_pricer: HestonPricer,
    strike: float,
    maturity: float,
    required_observables: tuple[BSMarketObservable, ...] = (
        "implied_vol",
        "price",
        "delta",
        "gamma",
        "vega",
    ),
) -> StateEnricher:
    """Populate BS observables from the current Heston-implied market price."""

    allowed_observables = {"implied_vol", "price", "delta", "gamma", "vega"}
    if any(observable not in allowed_observables for observable in required_observables):
        raise ValueError(
            "required_observables entries must be drawn from "
            "{'implied_vol', 'price', 'delta', 'gamma', 'vega'}."
        )
    if len(set(required_observables)) != len(required_observables):
        raise ValueError("required_observables cannot contain duplicates.")

    needs_market_price = len(required_observables) > 0
    needs_implied_vol = any(
        observable in {"implied_vol", "delta", "gamma", "vega"}
        for observable in required_observables
    )

    def enrich(state: SimulationState) -> SimulationState:
        if not required_observables:
            return state
        if state.spot is None:
            raise RuntimeError("state.spot is required for BS state enrichment.")
        if state.variance is None:
            raise RuntimeError(
                "state.variance is required for Heston market-implied BS state enrichment."
            )

        current_time = 0.0 if state.t is None else state.t
        tau = (
            _broadcast_time_like(maturity, reference=state.spot)
            - _broadcast_time_like(current_time, reference=state.spot)
        ).clamp_min(0.0)
        variance = state.variance.to(
            device=state.spot.device,
            dtype=state.spot.dtype,
        )

        market_price: torch.Tensor | None = None
        if needs_market_price:
            market_price = market_pricer.european_put_price(
                spot=state.spot,
                variance=variance,
                strike=strike,
                time_to_maturity=tau,
            )

        implied_vol: torch.Tensor | None = None
        if needs_implied_vol:
            assert market_price is not None
            implied_vol = bs_pricer.implied_volatility_from_price(
                option_price=market_price,
                option_type="put",
                spot=state.spot,
                strike=strike,
                time_to_maturity=tau,
                initial_volatility=variance.sqrt(),
                max_iterations=MARKET_IMPLIED_VOL_MAX_ITERATIONS,
            )

        bs_observables = None
        if any(
            observable in {"delta", "gamma", "vega"}
            for observable in required_observables
        ):
            assert implied_vol is not None
            bs_observables = bs_pricer.european_put_observables(
                spot=state.spot,
                strike=strike,
                time_to_maturity=tau,
                volatility=implied_vol,
            )

        if "implied_vol" in required_observables:
            state.bs_implied_vol = implied_vol
        if "price" in required_observables:
            state.bs_price = market_price
        if "delta" in required_observables:
            assert bs_observables is not None
            state.bs_delta = bs_observables.delta
        if "gamma" in required_observables:
            assert bs_observables is not None
            state.bs_gamma = bs_observables.gamma
        if "vega" in required_observables:
            assert bs_observables is not None
            state.bs_vega = bs_observables.vega
        return state

    return enrich


def evaluate_policy(
    *,
    policy_name: str,
    engine: HedgingEngine,
    control_grid: SimulationGrid,
    evaluation_simulation: SimulationResult,
    risk_measure: RiskMeasure,
) -> BenchmarkResult:
    engine.bind(control_grid)
    engine.policy.eval()
    with torch.no_grad():
        hedge_result = engine.run(evaluation_simulation)
    metrics = summarize_hedge_result(
        policy_name=policy_name,
        hedge_result=hedge_result,
        risk_measure=risk_measure,
    )
    return BenchmarkResult(metrics=metrics)


def train_and_evaluate_policy(
    *,
    policy_name: str,
    model: OuterMarketModel,
    engine: HedgingEngine,
    control_grid: SimulationGrid,
    risk_measure: RiskMeasure,
    optimizer: torch.optim.Optimizer,
    evaluation_simulation: SimulationResult,
    training_kwargs: dict[str, Any],
    pretraining_summary: PretrainingSummary | None = None,
) -> BenchmarkResult:
    trainer = HedgingTrainer(
        model=model,
        hedging_engine=engine,
        risk_measure=risk_measure,
        optimizer=optimizer,
    )
    trainer.set_control_grid(control_grid)
    training_summary = trainer.train(**training_kwargs)

    engine.policy.eval()
    with torch.no_grad():
        hedge_result = engine.run(evaluation_simulation)
    metrics = summarize_hedge_result(
        policy_name=policy_name,
        hedge_result=hedge_result,
        risk_measure=risk_measure,
    )
    return BenchmarkResult(
        metrics=metrics,
        training_summary=training_summary,
        pretraining_summary=pretraining_summary,
    )
