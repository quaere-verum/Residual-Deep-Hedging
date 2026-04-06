"""Core package for residual deep hedging experiments."""

from reshedge.evaluation.benchmark import (
    BenchmarkResult,
    ConstantHedgePolicy,
    evaluate_policy,
    make_black_scholes_state_enricher,
    make_heston_market_implied_black_scholes_state_enricher,
    make_surface_interpolated_black_scholes_state_enricher,
    train_and_evaluate_policy,
)
from reshedge.evaluation.metrics import HedgeMetrics, summarize_hedge_result
from reshedge.execution.hedge_result import HedgeResult
from reshedge.execution.hedging_engine import HedgingEngine
from reshedge.markets.gbm import GBMModel, GBMParameters
from reshedge.markets.heston import HestonModel, HestonSimulationParameters
from reshedge.markets.quoted import SurfaceAugmentedMarketModel
from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.policies.deep_policy import DeepPolicy, TimeIndexedDeepPolicy
from reshedge.policies.features import StateFeatureBuilder
from reshedge.policies.residual_policy import ImpliedResidualPolicy, ResidualPolicy
from reshedge.risk.entropic import EntropicRisk
from reshedge.risk.mse import MSERisk
from reshedge.pricing.black_scholes import (
    BlackScholesPricer,
    BlackScholesPutObservables,
)
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.products.european_put import EuropeanPut
from reshedge.products.european_put_spread import EuropeanPutSpread
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.surfaces.heston_surface import HestonSurfaceGenerator
from reshedge.surfaces.quoted_surface import (
    BaseQuotedSurfacePath,
    LazyQuotedSurfacePath,
    QuotedSurfacePath,
    QuotedSurfaceSnapshot,
    SurfaceGridDefinition,
    make_standard_surface_grid,
)
from reshedge.training.trainer import HedgingTrainer, TrainingSummary
from reshedge.training.pretraining import (
    PretrainingSummary,
    StateSupervisedPretrainer,
    make_state_tensor_target,
    make_uniform_inventory_sampler,
    zero_inventory_sampler,
)

__all__ = [
    "BenchmarkResult",
    "BSDeltaPolicy",
    "BlackScholesPricer",
    "BlackScholesPutObservables",
    "ConstantHedgePolicy",
    "DeepPolicy",
    "EntropicRisk",
    "evaluate_policy",
    "EuropeanPut",
    "EuropeanPutSpread",
    "HedgeMetrics",
    "HedgeResult",
    "HedgingEngine",
    "GBMModel",
    "GBMParameters",
    "HestonModel",
    "HestonPricingParameters",
    "HestonSimulationParameters",
    "HestonPricer",
    "HestonSurfaceGenerator",
    "HedgingTrainer",
    "ImpliedResidualPolicy",
    "PretrainingSummary",
    "make_black_scholes_state_enricher",
    "make_heston_market_implied_black_scholes_state_enricher",
    "make_state_tensor_target",
    "make_surface_interpolated_black_scholes_state_enricher",
    "make_standard_surface_grid",
    "make_uniform_inventory_sampler",
    "MSERisk",
    "BaseQuotedSurfacePath",
    "LazyQuotedSurfacePath",
    "QuotedSurfacePath",
    "QuotedSurfaceSnapshot",
    "ResidualPolicy",
    "SimulationGrid",
    "SimulationResult",
    "StateSupervisedPretrainer",
    "StateFeatureBuilder",
    "SurfaceAugmentedMarketModel",
    "SurfaceGridDefinition",
    "summarize_hedge_result",
    "TimeIndexedDeepPolicy",
    "TrainingSummary",
    "train_and_evaluate_policy",
    "zero_inventory_sampler",
]
