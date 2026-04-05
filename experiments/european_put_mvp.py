from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import random
import time
from typing import Any, Literal

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
import mlflow
from omegaconf import DictConfig, OmegaConf
import torch
from tabulate import tabulate

from reshedge.evaluation.benchmark import (
    BenchmarkResult,
    ConstantHedgePolicy,
    evaluate_policy,
    make_black_scholes_state_enricher,
    make_heston_market_implied_black_scholes_state_enricher,
    train_and_evaluate_policy,
)
from reshedge.evaluation.metrics import summarize_hedge_result
from reshedge.execution.hedge_result import HedgeResult
from reshedge.execution.hedging_engine import HedgingEngine, StateEnricher
from reshedge.markets.heston import HestonModel, HestonSimulationParameters
from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.policies.deep_policy import DeepPolicy, TimeIndexedDeepPolicy
from reshedge.policies.features import BSObservable, StateFeatureBuilder, VolatilityFeature
from reshedge.policies.residual_policy import ResidualPolicy
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.products.european_put import EuropeanPut
from reshedge.risk.entropic import EntropicRisk
from reshedge.risk.mse import MSERisk
from reshedge.risk.base import RiskMeasure
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.training.pretraining import (
    PretrainingSummary,
    StateSupervisedPretrainer,
    make_state_tensor_target,
    make_uniform_inventory_sampler,
    zero_inventory_sampler,
)


ObjectiveName = Literal["entropic", "mse"]
DeepPretrainingTargetName = Literal["none", "bs_delta"]
DeepPolicyArchitecture = Literal["shared", "time_indexed"]
BSObservationMode = Literal["market_implied", "constant_initial_implied_vol"]


def _maybe_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _log_progress(config: ExperimentConfig, message: str) -> None:
    if not config.verbose:
        return
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def _start_stage(config: ExperimentConfig, message: str) -> float:
    _log_progress(config, f"{message}...")
    return time.perf_counter()


def _finish_stage(
    config: ExperimentConfig,
    *,
    device: torch.device,
    start_time: float,
    message: str,
) -> None:
    _maybe_sync(device)
    elapsed = time.perf_counter() - start_time
    _log_progress(config, f"{message} ({elapsed:.2f}s)")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    seed: int
    device: str
    spot: float
    strike: float
    maturity: float
    outer_mu: float
    outer_v0: float
    outer_kappa: float
    outer_theta: float
    outer_vol_of_vol: float
    outer_rho: float
    market_kappa: float
    market_theta: float
    market_vol_of_vol: float
    market_rho: float
    bs_reference_vol: float
    risk_free_rate: float
    transaction_cost_rate: float
    max_abs_position: float
    hidden_sizes: tuple[int, ...]
    include_bs_greeks: bool
    deep_policy_architecture: DeepPolicyArchitecture
    bs_observation_mode: BSObservationMode
    deep_include_inventory: bool
    deep_include_implied_vol_feature: bool
    residual_include_inventory: bool
    residual_include_implied_vol_feature: bool
    deep_init_checkpoint_path: str | None
    deep_pretraining_target: DeepPretrainingTargetName
    deep_pretraining_iterations: int
    deep_pretraining_batch_size: int | None
    deep_pretraining_val_batch_size: int | None
    deep_pretraining_learning_rate: float | None
    deep_pretraining_inventory_uniform_bound: float
    train_iterations: int
    train_batch_size: int
    val_batch_size: int
    eval_batch_size: int
    learning_rate: float
    objective: ObjectiveName
    risk_aversion: float
    validate_every: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    early_stopping_warmup: int
    post_pretraining_scheduler_warmup_iterations: int
    post_pretraining_checkpoint_warmup_iterations: int
    post_pretraining_reload_best_checkpoint_on_lr_drop: bool
    lr_decay_factor: float
    lr_patience: int
    min_learning_rate: float
    max_grad_norm: float | None
    crn_refresh_freq: int | None
    verbose: bool
    reevaluation_num_batches: int
    reevaluation_batch_size: int | None
    reevaluation_seed_offset: int
    mlflow_experiment_name: str
    mlflow_tracking_uri: str | None
    mlflow_run_name: str | None
    annual_hedge_frequency: int | None = None
    n_hedge_dates: int | None = None
    deep_volatility_feature: VolatilityFeature = "none"
    residual_volatility_feature: VolatilityFeature = "none"

    @property
    def resolved_n_hedge_dates(self) -> int:
        if self.n_hedge_dates is not None:
            if self.n_hedge_dates <= 0:
                raise ValueError("n_hedge_dates must be strictly positive.")
            return self.n_hedge_dates
        if self.annual_hedge_frequency is None:
            raise ValueError(
                "Either annual_hedge_frequency or n_hedge_dates must be provided."
            )
        resolved = int(self.maturity * self.annual_hedge_frequency)
        if resolved <= 0:
            raise ValueError(
                "int(maturity * annual_hedge_frequency) must be strictly positive."
            )
        return resolved


def _config_from_hydra(cfg: DictConfig) -> ExperimentConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    hidden_sizes = resolved.get("hidden_sizes", [])
    if not isinstance(hidden_sizes, list) or not hidden_sizes:
        raise ValueError("hidden_sizes must be a non-empty list in the Hydra config.")
    objective = str(resolved["objective"])
    if objective not in {"entropic", "mse"}:
        raise ValueError("objective must be one of {'entropic', 'mse'}.")
    deep_policy_architecture = str(resolved.get("deep_policy_architecture", "shared"))
    if deep_policy_architecture not in {"shared", "time_indexed"}:
        raise ValueError(
            "deep_policy_architecture must be one of {'shared', 'time_indexed'}."
        )
    deep_pretraining_target = str(resolved.get("deep_pretraining_target", "none"))
    if deep_pretraining_target not in {"none", "bs_delta"}:
        raise ValueError("deep_pretraining_target must be one of {'none', 'bs_delta'}.")
    bs_observation_mode = str(resolved.get("bs_observation_mode", "market_implied"))
    if bs_observation_mode not in {"market_implied", "constant_initial_implied_vol"}:
        raise ValueError(
            "bs_observation_mode must be one of "
            "{'market_implied', 'constant_initial_implied_vol'}."
        )
    allowed_volatility_features = {"none", "variance", "realized_vol"}
    deep_volatility_feature = str(resolved.get("deep_volatility_feature", "none"))
    residual_volatility_feature = str(
        resolved.get("residual_volatility_feature", "none")
    )
    if deep_volatility_feature not in allowed_volatility_features:
        raise ValueError(
            "deep_volatility_feature must be one of {'none', 'variance', 'realized_vol'}."
        )
    if residual_volatility_feature not in allowed_volatility_features:
        raise ValueError(
            "residual_volatility_feature must be one of {'none', 'variance', 'realized_vol'}."
        )
    deep_pretraining_iterations = int(resolved.get("deep_pretraining_iterations", 0))
    if deep_pretraining_iterations < 0:
        raise ValueError("deep_pretraining_iterations must be non-negative.")
    deep_pretraining_inventory_uniform_bound = float(
        resolved.get("deep_pretraining_inventory_uniform_bound", 0.0)
    )
    if deep_pretraining_inventory_uniform_bound < 0.0:
        raise ValueError("deep_pretraining_inventory_uniform_bound must be non-negative.")
    post_pretraining_scheduler_warmup_iterations = int(
        resolved.get("post_pretraining_scheduler_warmup_iterations", 0)
    )
    if post_pretraining_scheduler_warmup_iterations < 0:
        raise ValueError(
            "post_pretraining_scheduler_warmup_iterations must be non-negative."
        )
    post_pretraining_checkpoint_warmup_iterations = int(
        resolved.get("post_pretraining_checkpoint_warmup_iterations", 0)
    )
    if post_pretraining_checkpoint_warmup_iterations < 0:
        raise ValueError(
            "post_pretraining_checkpoint_warmup_iterations must be non-negative."
        )
    annual_hedge_frequency_raw = resolved.get("annual_hedge_frequency")
    n_hedge_dates_raw = resolved.get("n_hedge_dates")
    if annual_hedge_frequency_raw is None and n_hedge_dates_raw is None:
        raise ValueError(
            "Either annual_hedge_frequency or n_hedge_dates must be provided."
        )
    annual_hedge_frequency = (
        None
        if annual_hedge_frequency_raw is None
        else int(annual_hedge_frequency_raw)
    )
    if annual_hedge_frequency is not None and annual_hedge_frequency <= 0:
        raise ValueError("annual_hedge_frequency must be strictly positive.")
    n_hedge_dates = None if n_hedge_dates_raw is None else int(n_hedge_dates_raw)
    if n_hedge_dates is not None and n_hedge_dates <= 0:
        raise ValueError("n_hedge_dates must be strictly positive.")
    if annual_hedge_frequency is None and n_hedge_dates is not None:
        maturity = float(resolved["maturity"])
        annual_hedge_frequency = max(int(round(n_hedge_dates / max(maturity, 1e-12))), 1)
    return ExperimentConfig(
        seed=int(resolved["seed"]),
        device=str(resolved["device"]),
        spot=float(resolved["spot"]),
        strike=float(resolved["strike"]),
        maturity=float(resolved["maturity"]),
        outer_mu=float(resolved["outer_mu"]),
        outer_v0=float(resolved["outer_v0"]),
        outer_kappa=float(resolved["outer_kappa"]),
        outer_theta=float(resolved["outer_theta"]),
        outer_vol_of_vol=float(resolved["outer_vol_of_vol"]),
        outer_rho=float(resolved["outer_rho"]),
        market_kappa=float(resolved["market_kappa"]),
        market_theta=float(resolved["market_theta"]),
        market_vol_of_vol=float(resolved["market_vol_of_vol"]),
        market_rho=float(resolved["market_rho"]),
        bs_reference_vol=float(resolved["bs_reference_vol"]),
        risk_free_rate=float(resolved["risk_free_rate"]),
        transaction_cost_rate=float(resolved["transaction_cost_rate"]),
        max_abs_position=float(resolved["max_abs_position"]),
        hidden_sizes=tuple(int(size) for size in hidden_sizes),
        include_bs_greeks=bool(resolved["include_bs_greeks"]),
        deep_policy_architecture=deep_policy_architecture,
        bs_observation_mode=bs_observation_mode,
        deep_include_inventory=bool(resolved.get("deep_include_inventory", True)),
        deep_include_implied_vol_feature=bool(
            resolved.get("deep_include_implied_vol_feature", False)
        ),
        residual_include_inventory=bool(
            resolved.get("residual_include_inventory", True)
        ),
        residual_include_implied_vol_feature=bool(
            resolved.get("residual_include_implied_vol_feature", False)
        ),
        deep_init_checkpoint_path=(
            None
            if resolved.get("deep_init_checkpoint_path") in {None, ""}
            else str(resolved["deep_init_checkpoint_path"])
        ),
        deep_pretraining_target=deep_pretraining_target,
        deep_pretraining_iterations=deep_pretraining_iterations,
        deep_pretraining_batch_size=(
            None
            if resolved.get("deep_pretraining_batch_size") is None
            else int(resolved["deep_pretraining_batch_size"])
        ),
        deep_pretraining_val_batch_size=(
            None
            if resolved.get("deep_pretraining_val_batch_size") is None
            else int(resolved["deep_pretraining_val_batch_size"])
        ),
        deep_pretraining_learning_rate=(
            None
            if resolved.get("deep_pretraining_learning_rate") is None
            else float(resolved["deep_pretraining_learning_rate"])
        ),
        deep_pretraining_inventory_uniform_bound=deep_pretraining_inventory_uniform_bound,
        train_iterations=int(resolved["train_iterations"]),
        train_batch_size=int(resolved["train_batch_size"]),
        val_batch_size=int(resolved["val_batch_size"]),
        eval_batch_size=int(resolved["eval_batch_size"]),
        learning_rate=float(resolved["learning_rate"]),
        objective=objective,
        risk_aversion=float(resolved["risk_aversion"]),
        validate_every=int(resolved["validate_every"]),
        early_stopping_patience=int(resolved["early_stopping_patience"]),
        early_stopping_min_delta=float(resolved["early_stopping_min_delta"]),
        early_stopping_warmup=int(resolved["early_stopping_warmup"]),
        post_pretraining_scheduler_warmup_iterations=(
            post_pretraining_scheduler_warmup_iterations
        ),
        post_pretraining_checkpoint_warmup_iterations=(
            post_pretraining_checkpoint_warmup_iterations
        ),
        post_pretraining_reload_best_checkpoint_on_lr_drop=bool(
            resolved.get("post_pretraining_reload_best_checkpoint_on_lr_drop", True)
        ),
        lr_decay_factor=float(resolved["lr_decay_factor"]),
        lr_patience=int(resolved["lr_patience"]),
        min_learning_rate=float(resolved["min_learning_rate"]),
        max_grad_norm=(
            None
            if resolved.get("max_grad_norm") is None
            else float(resolved["max_grad_norm"])
        ),
        crn_refresh_freq=(
            None
            if resolved.get("crn_refresh_freq") is None
            else int(resolved["crn_refresh_freq"])
        ),
        verbose=bool(resolved["verbose"]),
        reevaluation_num_batches=int(resolved["reevaluation_num_batches"]),
        reevaluation_batch_size=(
            None
            if resolved.get("reevaluation_batch_size") is None
            else int(resolved["reevaluation_batch_size"])
        ),
        reevaluation_seed_offset=int(resolved["reevaluation_seed_offset"]),
        mlflow_experiment_name=str(resolved["mlflow_experiment_name"]),
        mlflow_tracking_uri=(
            None
            if resolved.get("mlflow_tracking_uri") in {None, ""}
            else str(resolved["mlflow_tracking_uri"])
        ),
        mlflow_run_name=(
            None
            if resolved.get("mlflow_run_name") in {None, ""}
            else str(resolved["mlflow_run_name"])
        ),
        annual_hedge_frequency=annual_hedge_frequency,
        n_hedge_dates=(n_hedge_dates if annual_hedge_frequency_raw is None else None),
        deep_volatility_feature=deep_volatility_feature,
        residual_volatility_feature=residual_volatility_feature,
    )


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _make_risk_measure(
    config: ExperimentConfig,
    *,
    device: torch.device,
) -> RiskMeasure:
    if config.objective == "entropic":
        return EntropicRisk(risk_aversion=config.risk_aversion).to(device)
    if config.objective == "mse":
        return MSERisk().to(device)
    raise ValueError(f"Unsupported objective: {config.objective}")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_model(config: ExperimentConfig, device: torch.device) -> HestonModel:
    return HestonModel(
        HestonSimulationParameters(
            s0=config.spot,
            v0=config.outer_v0,
            mu=config.outer_mu,
            kappa=config.outer_kappa,
            theta=config.outer_theta,
            vol_of_vol=config.outer_vol_of_vol,
            rho=config.outer_rho,
        )
    ).to(device)


def _make_market_pricer(
    config: ExperimentConfig,
    device: torch.device,
) -> HestonPricer:
    return HestonPricer(
        HestonPricingParameters(
            kappa=config.market_kappa,
            theta=config.market_theta,
            vol_of_vol=config.market_vol_of_vol,
            rho=config.market_rho,
        )
    ).to(device)


def _make_black_scholes_pricer(
    config: ExperimentConfig,
    device: torch.device,
) -> BlackScholesPricer:
    return BlackScholesPricer(
        volatility=config.bs_reference_vol,
        risk_free_rate=config.risk_free_rate,
    ).to(device)


def _make_state_enricher(
    config: ExperimentConfig,
    *,
    black_scholes_pricer: BlackScholesPricer,
    market_pricer: HestonPricer,
    required_observables: tuple[BSObservable, ...],
) -> StateEnricher:
    if config.bs_observation_mode == "market_implied":
        return make_heston_market_implied_black_scholes_state_enricher(
            bs_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            strike=config.strike,
            maturity=config.maturity,
            required_observables=required_observables,
        )
    if config.bs_observation_mode == "constant_initial_implied_vol":
        initial_market_price = market_pricer.european_put_price(
            spot=torch.tensor([config.spot], device=_resolve_device(config.device), dtype=torch.float32),
            variance=torch.tensor([config.outer_v0], device=_resolve_device(config.device), dtype=torch.float32),
            strike=config.strike,
            time_to_maturity=torch.tensor(
                [config.maturity],
                device=_resolve_device(config.device),
                dtype=torch.float32,
            ),
        )
        constant_initial_implied_vol = float(
            black_scholes_pricer.implied_volatility_from_price(
                option_price=initial_market_price,
                option_type="put",
                spot=torch.tensor([config.spot], device=_resolve_device(config.device), dtype=torch.float32),
                strike=config.strike,
                time_to_maturity=torch.tensor(
                    [config.maturity],
                    device=_resolve_device(config.device),
                    dtype=torch.float32,
                ),
                max_iterations=32,
            ).item()
        )
        return make_black_scholes_state_enricher(
            pricer=black_scholes_pricer,
            strike=config.strike,
            maturity=config.maturity,
            constant_volatility=constant_initial_implied_vol,
            required_observables=required_observables,
        )
    raise ValueError(f"Unsupported bs_observation_mode: {config.bs_observation_mode}")


def _make_control_grid(config: ExperimentConfig, device: torch.device) -> SimulationGrid:
    time_grid = torch.linspace(
        0.0,
        config.maturity,
        config.resolved_n_hedge_dates + 1,
        device=device,
        dtype=torch.float32,
    )[:-1]
    return SimulationGrid(time_grid=time_grid)


def _make_feature_builder(
    config: ExperimentConfig,
    *,
    device: torch.device,
    volatility_feature: VolatilityFeature,
    include_time_to_maturity: bool = True,
    include_inventory: bool = True,
    include_implied_vol_feature: bool = False,
) -> StateFeatureBuilder:
    bs_observables: tuple[BSObservable, ...] = ()
    if include_implied_vol_feature:
        bs_observables += ("implied_vol",)
    if config.include_bs_greeks:
        bs_observables += ("delta", "gamma", "vega")
    return StateFeatureBuilder(
        strike=config.strike,
        maturity=config.maturity,
        include_log_moneyness=True,
        include_time_to_maturity=include_time_to_maturity,
        include_inventory=include_inventory,
        volatility_feature=volatility_feature,
        bs_observables=bs_observables,
    ).to(device)


def _make_deep_policy(
    config: ExperimentConfig,
    *,
    feature_builder: StateFeatureBuilder,
    control_grid: SimulationGrid,
    device: torch.device,
) -> DeepPolicy | TimeIndexedDeepPolicy:
    if config.deep_policy_architecture == "shared":
        return DeepPolicy(
            feature_builder=feature_builder,
            hidden_sizes=config.hidden_sizes,
            position_limit=None,
        ).to(device)
    if config.deep_policy_architecture == "time_indexed":
        return TimeIndexedDeepPolicy(
            feature_builder=feature_builder,
            decision_times=control_grid.time_grid,
            hidden_sizes=config.hidden_sizes,
            position_limit=None,
        ).to(device)
    raise ValueError(
        f"Unsupported deep_policy_architecture: {config.deep_policy_architecture}"
    )


def _merge_required_observables(
    *observables: tuple[BSObservable, ...],
) -> tuple[BSObservable, ...]:
    merged: list[BSObservable] = []
    for group in observables:
        for observable in group:
            if observable not in merged:
                merged.append(observable)
    return tuple(merged)


def _initial_market_cash(
    config: ExperimentConfig,
    *,
    market_pricer: HestonPricer,
    device: torch.device,
) -> float:
    return float(
        market_pricer.european_put_price(
            spot=torch.tensor([config.spot], device=device, dtype=torch.float32),
            variance=torch.tensor([config.outer_v0], device=device, dtype=torch.float32),
            strike=config.strike,
            time_to_maturity=torch.tensor(
                [config.maturity],
                device=device,
                dtype=torch.float32,
            ),
        ).item()
    )


def _save_metrics_csv(
    *,
    path: Path,
    benchmark_results: dict[str, BenchmarkResult],
) -> None:
    fieldnames = list(next(iter(benchmark_results.values())).metrics.to_dict().keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name in benchmark_results:
            writer.writerow(benchmark_results[name].metrics.to_dict())


def _save_metric_rows_csv(
    *,
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        raise ValueError("rows must contain at least one metrics record.")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _save_summary_json(
    *,
    path: Path,
    config: ExperimentConfig,
    benchmark_results: dict[str, BenchmarkResult],
    initial_cash: float,
) -> None:
    payload: dict[str, Any] = {
        "config": asdict(config),
        "initial_cash": initial_cash,
        "results": {name: result.to_dict() for name, result in benchmark_results.items()},
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _concat_hedge_results(hedge_results: list[HedgeResult]) -> HedgeResult:
    if not hedge_results:
        raise ValueError("hedge_results must contain at least one element.")

    benchmark_paths = [result.benchmark_delta_path for result in hedge_results]
    benchmark_delta_path = None
    if benchmark_paths[0] is not None:
        benchmark_delta_path = torch.cat(
            [path for path in benchmark_paths if path is not None],
            dim=0,
        )

    return HedgeResult(
        pnl=torch.cat([result.pnl for result in hedge_results], dim=0),
        terminal_wealth=torch.cat(
            [result.terminal_wealth for result in hedge_results],
            dim=0,
        ),
        payoff=torch.cat([result.payoff for result in hedge_results], dim=0),
        inventory_path=torch.cat(
            [result.inventory_path for result in hedge_results],
            dim=0,
        ),
        trade_path=torch.cat([result.trade_path for result in hedge_results], dim=0),
        transaction_cost_path=torch.cat(
            [result.transaction_cost_path for result in hedge_results],
            dim=0,
        ),
        wealth_path=torch.cat([result.wealth_path for result in hedge_results], dim=0),
        benchmark_delta_path=benchmark_delta_path,
    )


def _save_resolved_config(
    *,
    path: Path,
    cfg: DictConfig,
) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _save_training_curves_json(
    *,
    path: Path,
    benchmark_results: dict[str, BenchmarkResult],
) -> None:
    payload: dict[str, Any] = {}
    for policy_name, result in benchmark_results.items():
        if result.training_summary is None:
            continue
        payload[policy_name] = {
            "train_losses": result.training_summary.train_losses,
            "val_losses": result.training_summary.val_losses,
            "learning_rates": result.training_summary.learning_rates,
            "best_val_loss": result.training_summary.best_val_loss,
            "best_iteration": result.training_summary.best_iteration,
            "stopped_early": result.training_summary.stopped_early,
            "stop_reason": result.training_summary.stop_reason,
            "elapsed_seconds": result.training_summary.elapsed_seconds,
        }
        if result.pretraining_summary is not None:
            payload[policy_name]["pretraining"] = {
                "train_losses": result.pretraining_summary.train_losses,
                "val_losses": result.pretraining_summary.val_losses,
                "learning_rates": result.pretraining_summary.learning_rates,
                "best_val_loss": result.pretraining_summary.best_val_loss,
                "best_iteration": result.pretraining_summary.best_iteration,
                "stopped_early": result.pretraining_summary.stopped_early,
                "stop_reason": result.pretraining_summary.stop_reason,
                "elapsed_seconds": result.pretraining_summary.elapsed_seconds,
            }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _save_policy_checkpoint(
    *,
    path: Path,
    policy_name: str,
    policy: torch.nn.Module,
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> None:
    torch.save(
        {
            "policy_name": policy_name,
            "state_dict": policy.state_dict(),
            "config": asdict(config),
            "metrics": metrics,
        },
        path,
    )


def _resolve_tracking_uri(config: ExperimentConfig) -> str:
    if config.mlflow_tracking_uri is not None:
        return config.mlflow_tracking_uri
    return (Path(get_original_cwd()) / "mlruns").resolve().as_uri()


def _format_param_value(value: Any) -> str | float | int:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, tuple):
        return json.dumps(list(value))
    return json.dumps(value)


def _log_config_to_mlflow(config: ExperimentConfig) -> None:
    mlflow.log_params(
        {
            key: _format_param_value(value)
            for key, value in asdict(config).items()
            if value is not None
        }
    )


def _log_results_to_mlflow(
    *,
    benchmark_results: dict[str, BenchmarkResult],
    initial_cash: float,
) -> None:
    mlflow.log_metric("initial_cash", initial_cash)
    for policy_name, result in benchmark_results.items():
        metrics = result.metrics.to_dict()
        for metric_name, metric_value in metrics.items():
            if metric_name == "policy_name":
                continue
            mlflow.log_metric(f"{policy_name}.{metric_name}", float(metric_value))

        training_summary = result.training_summary
        if training_summary is None:
            continue

        mlflow.log_metric(f"{policy_name}.best_val_loss", training_summary.best_val_loss)
        mlflow.log_metric(f"{policy_name}.best_iteration", float(training_summary.best_iteration))
        mlflow.log_metric(
            f"{policy_name}.elapsed_seconds",
            training_summary.elapsed_seconds,
        )
        for step, loss in enumerate(training_summary.train_losses):
            mlflow.log_metric(f"{policy_name}.train_loss", loss, step=step)
        for step, loss in enumerate(training_summary.val_losses):
            mlflow.log_metric(f"{policy_name}.val_loss", loss, step=step)

        pretraining_summary = result.pretraining_summary
        if pretraining_summary is None:
            continue

        mlflow.log_metric(
            f"{policy_name}.pretraining.best_val_loss",
            pretraining_summary.best_val_loss,
        )
        mlflow.log_metric(
            f"{policy_name}.pretraining.best_iteration",
            float(pretraining_summary.best_iteration),
        )
        mlflow.log_metric(
            f"{policy_name}.pretraining.elapsed_seconds",
            pretraining_summary.elapsed_seconds,
        )
        for step, loss in enumerate(pretraining_summary.train_losses):
            mlflow.log_metric(f"{policy_name}.pretraining.train_loss", loss, step=step)
        for step, loss in enumerate(pretraining_summary.val_losses):
            mlflow.log_metric(f"{policy_name}.pretraining.val_loss", loss, step=step)


def _log_artifacts_to_mlflow(*, output_dir: Path) -> None:
    for artifact_name in (
        "metrics.csv",
        "summary.json",
        "training_curves.json",
        "resolved_config.yaml",
    ):
        artifact_path = output_dir / artifact_name
        if artifact_path.exists():
            mlflow.log_artifact(str(artifact_path))
    for pattern in ("reevaluation_*.json", "reevaluation_*.csv"):
        for artifact_path in output_dir.glob(pattern):
            mlflow.log_artifact(str(artifact_path))
    checkpoints_dir = output_dir / "checkpoints"
    if checkpoints_dir.exists():
        mlflow.log_artifacts(str(checkpoints_dir), artifact_path="checkpoints")


def _training_kwargs(
    config: ExperimentConfig,
    *,
    use_post_pretraining_schedule: bool = False,
) -> dict[str, Any]:
    early_stopping_warmup = config.early_stopping_warmup
    scheduler_warmup_iterations = 0
    checkpoint_warmup_iterations = 0
    reload_best_checkpoint_on_lr_drop = True
    if use_post_pretraining_schedule:
        scheduler_warmup_iterations = (
            config.post_pretraining_scheduler_warmup_iterations
        )
        checkpoint_warmup_iterations = (
            config.post_pretraining_checkpoint_warmup_iterations
        )
        early_stopping_warmup = max(
            early_stopping_warmup,
            scheduler_warmup_iterations,
            checkpoint_warmup_iterations,
        )
        reload_best_checkpoint_on_lr_drop = (
            config.post_pretraining_reload_best_checkpoint_on_lr_drop
        )
    return {
        "n_iterations": config.train_iterations,
        "batch_size": config.train_batch_size,
        "val_batch_size": config.val_batch_size,
        "validate_every": config.validate_every,
        "early_stopping_patience": config.early_stopping_patience,
        "early_stopping_min_delta": config.early_stopping_min_delta,
        "early_stopping_warmup": early_stopping_warmup,
        "scheduler_warmup_iterations": scheduler_warmup_iterations,
        "checkpoint_warmup_iterations": checkpoint_warmup_iterations,
        "lr_decay_factor": config.lr_decay_factor,
        "lr_patience": config.lr_patience,
        "min_learning_rate": config.min_learning_rate,
        "reload_best_checkpoint_on_lr_drop": reload_best_checkpoint_on_lr_drop,
        "max_grad_norm": config.max_grad_norm,
        "crn_refresh_freq": config.crn_refresh_freq,
        "verbose": config.verbose,
    }


def _deep_pretraining_kwargs(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "n_iterations": config.deep_pretraining_iterations,
        "batch_size": config.deep_pretraining_batch_size or config.train_batch_size,
        "val_batch_size": (
            config.deep_pretraining_val_batch_size or config.val_batch_size
        ),
        "validate_every": config.validate_every,
        "early_stopping_patience": config.early_stopping_patience,
        "early_stopping_min_delta": config.early_stopping_min_delta,
        "early_stopping_warmup": config.early_stopping_warmup,
        "lr_decay_factor": config.lr_decay_factor,
        "lr_patience": config.lr_patience,
        "min_learning_rate": config.min_learning_rate,
        "max_grad_norm": config.max_grad_norm,
        "crn_refresh_freq": config.crn_refresh_freq,
        "verbose": config.verbose,
    }


def _make_deep_pretraining_target(
    config: ExperimentConfig,
) -> tuple[Any | None, tuple[BSObservable, ...]]:
    if config.deep_pretraining_target == "none":
        return None, ()
    if config.deep_pretraining_target == "bs_delta":
        return make_state_tensor_target("bs_delta"), ("delta",)
    raise ValueError(f"Unsupported deep_pretraining_target: {config.deep_pretraining_target}")


def _maybe_pretrain_deep_policy(
    *,
    config: ExperimentConfig,
    policy: DeepPolicy | TimeIndexedDeepPolicy,
    control_grid: SimulationGrid,
    feature_builder: StateFeatureBuilder,
    black_scholes_pricer: BlackScholesPricer,
    market_pricer: HestonPricer,
    device: torch.device,
) -> PretrainingSummary | None:
    target_fn, required_observables = _make_deep_pretraining_target(config)
    if target_fn is None:
        _log_progress(
            config,
            "Deep pretraining skipped: deep_pretraining_target='none'.",
        )
        return None
    if config.deep_pretraining_iterations <= 0:
        _log_progress(
            config,
            "Deep pretraining skipped: deep_pretraining_iterations <= 0.",
        )
        return None

    _log_progress(
        config,
        "Deep pretraining setup: "
        f"iterations={config.deep_pretraining_iterations}, "
        f"batch_size={config.deep_pretraining_batch_size or config.train_batch_size}, "
        f"val_batch_size={config.deep_pretraining_val_batch_size or config.val_batch_size}, "
        f"required_observables={_merge_required_observables(required_observables, feature_builder.required_bs_observables())}",
    )
    pretraining_state_enricher = _make_state_enricher(
        config,
        black_scholes_pricer=black_scholes_pricer,
        market_pricer=market_pricer,
        required_observables=_merge_required_observables(
            required_observables,
            feature_builder.required_bs_observables(),
        ),
    )
    if config.deep_pretraining_inventory_uniform_bound > 0.0:
        inventory_sampler = make_uniform_inventory_sampler(
            config.deep_pretraining_inventory_uniform_bound
        )
    else:
        inventory_sampler = zero_inventory_sampler

    pretraining_model = _make_model(config, device)
    pretraining_optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=config.deep_pretraining_learning_rate or config.learning_rate,
    )
    pretrainer = StateSupervisedPretrainer(
        model=pretraining_model,
        policy=policy,
        optimizer=pretraining_optimizer,
        target=target_fn,
        state_enricher=pretraining_state_enricher,
        inventory_sampler=inventory_sampler,
    )
    pretrainer.set_control_grid(control_grid)
    stage_start = _start_stage(config, "Deep pretraining")
    summary = pretrainer.train(**_deep_pretraining_kwargs(config))
    _finish_stage(
        config,
        device=device,
        start_time=stage_start,
        message=(
            "Deep pretraining finished: "
            f"best_val={summary.best_val_loss:.6f}, "
            f"best_iter={summary.best_iteration}, "
            f"stop_reason={summary.stop_reason}"
        ),
    )
    return summary


def _maybe_initialize_deep_policy_from_checkpoint(
    *,
    config: ExperimentConfig,
    policy: DeepPolicy | TimeIndexedDeepPolicy,
    device: torch.device,
) -> bool:
    if config.deep_init_checkpoint_path is None:
        return False

    checkpoint_path = Path(config.deep_init_checkpoint_path).expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "state_dict" not in payload:
        raise ValueError(
            f"Deep init checkpoint at {checkpoint_path} does not contain a state_dict."
        )
    policy.load_state_dict(payload["state_dict"])
    return True


def _run_pooled_reevaluation(
    *,
    config: ExperimentConfig,
    device: torch.device,
    control_grid: SimulationGrid,
    risk_measure: RiskMeasure,
    engines: dict[str, HedgingEngine],
) -> dict[str, Any] | None:
    if config.reevaluation_num_batches <= 0:
        return None

    overall_start = _start_stage(
        config,
        "Pooled reevaluation "
        f"(num_batches={config.reevaluation_num_batches}, "
        f"batch_size={config.reevaluation_batch_size or config.eval_batch_size})",
    )
    product = EuropeanPut(maturity=config.maturity, strike=config.strike).to(device)
    pooled_hedge_results: dict[str, list[HedgeResult]] = {
        name: [] for name in engines
    }
    per_seed_results: list[dict[str, Any]] = []
    seeds: list[int] = []
    batch_size = config.reevaluation_batch_size or config.eval_batch_size

    for engine in engines.values():
        engine.bind(control_grid)
        engine.policy.eval()

    for batch_idx in range(config.reevaluation_num_batches):
        batch_start = _start_stage(
            config,
            f"Pooled reevaluation batch {batch_idx + 1}/{config.reevaluation_num_batches}",
        )
        seed = config.seed + config.reevaluation_seed_offset + batch_idx
        seeds.append(seed)

        evaluation_model = _make_model(config, device)
        master_grid = control_grid.merge(product.get_timegrid())
        evaluation_model.bind(master_grid)
        evaluation_generator = torch.Generator(device=device.type).manual_seed(seed)
        evaluation_simulation = evaluation_model.simulate(
            batch_size=batch_size,
            generator=evaluation_generator,
        )

        seed_payload: dict[str, Any] = {"seed": seed}
        for policy_name, engine in engines.items():
            with torch.no_grad():
                hedge_result = engine.run(evaluation_simulation)
            pooled_hedge_results[policy_name].append(hedge_result)
            seed_payload[policy_name] = summarize_hedge_result(
                policy_name=policy_name,
                hedge_result=hedge_result,
                risk_measure=risk_measure,
            ).to_dict()
        per_seed_results.append(seed_payload)
        _finish_stage(
            config,
            device=device,
            start_time=batch_start,
            message=f"Pooled reevaluation batch {batch_idx + 1} complete",
        )

    pooled_metrics = {
        policy_name: summarize_hedge_result(
            policy_name=policy_name,
            hedge_result=_concat_hedge_results(results),
            risk_measure=risk_measure,
        ).to_dict()
        for policy_name, results in pooled_hedge_results.items()
    }

    payload: dict[str, Any] = {
        "pooled_batch_size": batch_size * config.reevaluation_num_batches,
        "batch_size_per_seed": batch_size,
        "seeds": seeds,
        "results": pooled_metrics,
        "per_seed_results": per_seed_results,
    }
    if "residual" in pooled_metrics and "bs_delta" in pooled_metrics:
        payload["residual_minus_bs_delta_risk"] = (
            pooled_metrics["residual"]["risk"] - pooled_metrics["bs_delta"]["risk"]
        )
    _finish_stage(
        config,
        device=device,
        start_time=overall_start,
        message="Pooled reevaluation finished",
    )
    return payload


def run_experiment(
    config: ExperimentConfig,
    *,
    output_dir: Path,
) -> tuple[dict[str, BenchmarkResult], float]:
    device = _resolve_device(config.device)
    _set_seed(config.seed)
    experiment_start = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    _log_progress(
        config,
        "Run configuration: "
        f"device={device}, objective={config.objective}, "
        f"deep_architecture={config.deep_policy_architecture}, "
        f"hidden_sizes={list(config.hidden_sizes)}, "
        f"include_bs_greeks={config.include_bs_greeks}",
    )
    _log_progress(
        config,
        "Feature setup: "
        f"deep_inventory={config.deep_include_inventory}, "
        f"deep_implied_vol={config.deep_include_implied_vol_feature}, "
        f"residual_inventory={config.residual_include_inventory}, "
        f"residual_implied_vol={config.residual_include_implied_vol_feature}",
    )

    setup_start = _start_stage(config, "Experiment setup")
    product = EuropeanPut(
        maturity=config.maturity,
        strike=config.strike,
    ).to(device)
    market_pricer = _make_market_pricer(config, device)
    black_scholes_pricer = _make_black_scholes_pricer(config, device)
    risk_measure = _make_risk_measure(config, device=device)
    control_grid = _make_control_grid(config, device)
    initial_cash = _initial_market_cash(
        config,
        market_pricer=market_pricer,
        device=device,
    )
    deep_feature_builder = _make_feature_builder(
        config,
        device=device,
        volatility_feature=config.deep_volatility_feature,
        include_time_to_maturity=(config.deep_policy_architecture != "time_indexed"),
        include_inventory=config.deep_include_inventory,
        include_implied_vol_feature=config.deep_include_implied_vol_feature,
    )
    residual_feature_builder = _make_feature_builder(
        config,
        device=device,
        volatility_feature=config.residual_volatility_feature,
        include_inventory=config.residual_include_inventory,
        include_implied_vol_feature=config.residual_include_implied_vol_feature,
    )

    evaluation_model = _make_model(config, device)
    master_grid = control_grid.merge(product.get_timegrid())
    evaluation_model.bind(master_grid)
    evaluation_generator = torch.Generator(device=device.type).manual_seed(
        config.seed + 10_000
    )
    evaluation_simulation = evaluation_model.simulate(
        batch_size=config.eval_batch_size,
        generator=evaluation_generator,
    )
    _finish_stage(
        config,
        device=device,
        start_time=setup_start,
        message="Experiment setup complete",
    )

    benchmark_results: dict[str, BenchmarkResult] = {}

    no_hedge_engine = HedgingEngine(
        product=EuropeanPut(maturity=config.maturity, strike=config.strike).to(device),
        policy=ConstantHedgePolicy(0.0).to(device),
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=None,
    )
    no_hedge_start = _start_stage(config, "Evaluating no_hedge benchmark")
    benchmark_results["no_hedge"] = evaluate_policy(
        policy_name="no_hedge",
        engine=no_hedge_engine,
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )
    _finish_stage(
        config,
        device=device,
        start_time=no_hedge_start,
        message="Evaluating no_hedge benchmark complete",
    )

    bs_delta_engine = HedgingEngine(
        product=EuropeanPut(maturity=config.maturity, strike=config.strike).to(device),
        policy=BSDeltaPolicy().to(device),
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=_make_state_enricher(
            config,
            black_scholes_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            required_observables=("delta",),
        ),
    )
    bs_start = _start_stage(config, "Evaluating bs_delta benchmark")
    benchmark_results["bs_delta"] = evaluate_policy(
        policy_name="bs_delta",
        engine=bs_delta_engine,
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )
    _finish_stage(
        config,
        device=device,
        start_time=bs_start,
        message="Evaluating bs_delta benchmark complete",
    )

    _set_seed(config.seed + 1)
    _log_progress(
        config,
        "Deep policy setup: "
        f"required_observables={deep_feature_builder.required_bs_observables()}",
    )
    deep_policy = _make_deep_policy(
        config,
        feature_builder=deep_feature_builder,
        control_grid=control_grid,
        device=device,
    )
    deep_initialized_from_checkpoint = _maybe_initialize_deep_policy_from_checkpoint(
        config=config,
        policy=deep_policy,
        device=device,
    )
    deep_pretraining_summary = _maybe_pretrain_deep_policy(
        config=config,
        policy=deep_policy,
        control_grid=control_grid,
        feature_builder=deep_feature_builder,
        black_scholes_pricer=black_scholes_pricer,
        market_pricer=market_pricer,
        device=device,
    )
    deep_uses_post_pretraining_schedule = (
        deep_initialized_from_checkpoint or deep_pretraining_summary is not None
    )
    if deep_uses_post_pretraining_schedule:
        _log_progress(
            config,
            "Deep fine-tuning adaptation schedule: "
            f"scheduler_warmup={config.post_pretraining_scheduler_warmup_iterations}, "
            f"checkpoint_warmup={config.post_pretraining_checkpoint_warmup_iterations}, "
            f"reload_best_on_lr_drop={config.post_pretraining_reload_best_checkpoint_on_lr_drop}",
        )
    deep_model = _make_model(config, device)
    deep_engine = HedgingEngine(
        product=EuropeanPut(maturity=config.maturity, strike=config.strike).to(device),
        policy=deep_policy,
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=(
            None
            if not deep_feature_builder.required_bs_observables()
            else _make_state_enricher(
                config,
                black_scholes_pricer=black_scholes_pricer,
                market_pricer=market_pricer,
                required_observables=deep_feature_builder.required_bs_observables(),
            )
        ),
    )
    deep_optimizer = torch.optim.Adam(deep_policy.parameters(), lr=config.learning_rate)
    deep_start = _start_stage(config, "Training deep policy")
    benchmark_results["deep"] = train_and_evaluate_policy(
        policy_name="deep",
        model=deep_model,
        engine=deep_engine,
        control_grid=control_grid,
        risk_measure=risk_measure,
        optimizer=deep_optimizer,
        evaluation_simulation=evaluation_simulation,
        training_kwargs=_training_kwargs(
            config,
            use_post_pretraining_schedule=deep_uses_post_pretraining_schedule,
        ),
        pretraining_summary=deep_pretraining_summary,
    )
    _finish_stage(
        config,
        device=device,
        start_time=deep_start,
        message=(
            "Training deep policy complete: "
            f"risk={benchmark_results['deep'].metrics.risk:.6f}, "
            f"best_val={benchmark_results['deep'].training_summary.best_val_loss:.6f}, "
            f"stop_reason={benchmark_results['deep'].training_summary.stop_reason}"
        ),
    )
    _save_policy_checkpoint(
        path=checkpoints_dir / "deep.pt",
        policy_name="deep",
        policy=deep_policy,
        config=config,
        metrics=benchmark_results["deep"].metrics.to_dict(),
    )

    _set_seed(config.seed + 2)
    _log_progress(
        config,
        "Residual policy setup: "
        f"required_observables={_merge_required_observables(('delta',), residual_feature_builder.required_bs_observables())}",
    )
    residual_policy = ResidualPolicy(
        benchmark_policy=BSDeltaPolicy().to(device),
        feature_builder=residual_feature_builder,
        hidden_sizes=config.hidden_sizes,
        zero_init_output=True,
    ).to(device)
    residual_model = _make_model(config, device)
    residual_engine = HedgingEngine(
        product=EuropeanPut(maturity=config.maturity, strike=config.strike).to(device),
        policy=residual_policy,
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=_make_state_enricher(
            config,
            black_scholes_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            required_observables=_merge_required_observables(
                ("delta",),
                residual_feature_builder.required_bs_observables(),
            ),
        ),
    )
    residual_optimizer = torch.optim.Adam(
        residual_policy.parameters(),
        lr=config.learning_rate,
    )
    residual_start = _start_stage(config, "Training residual policy")
    benchmark_results["residual"] = train_and_evaluate_policy(
        policy_name="residual",
        model=residual_model,
        engine=residual_engine,
        control_grid=control_grid,
        risk_measure=risk_measure,
        optimizer=residual_optimizer,
        evaluation_simulation=evaluation_simulation,
        training_kwargs=_training_kwargs(config),
    )
    _finish_stage(
        config,
        device=device,
        start_time=residual_start,
        message=(
            "Training residual policy complete: "
            f"risk={benchmark_results['residual'].metrics.risk:.6f}, "
            f"best_val={benchmark_results['residual'].training_summary.best_val_loss:.6f}, "
            f"stop_reason={benchmark_results['residual'].training_summary.stop_reason}"
        ),
    )
    _save_policy_checkpoint(
        path=checkpoints_dir / "residual.pt",
        policy_name="residual",
        policy=residual_policy,
        config=config,
        metrics=benchmark_results["residual"].metrics.to_dict(),
    )

    _save_metrics_csv(
        path=output_dir / "metrics.csv",
        benchmark_results=benchmark_results,
    )
    _save_summary_json(
        path=output_dir / "summary.json",
        config=config,
        benchmark_results=benchmark_results,
        initial_cash=initial_cash,
    )
    _save_training_curves_json(
        path=output_dir / "training_curves.json",
        benchmark_results=benchmark_results,
    )

    reevaluation_summary = _run_pooled_reevaluation(
        config=config,
        device=device,
        control_grid=control_grid,
        risk_measure=risk_measure,
        engines={
            "no_hedge": no_hedge_engine,
            "bs_delta": bs_delta_engine,
            "deep": deep_engine,
            "residual": residual_engine,
        },
    )
    if reevaluation_summary is not None:
        pooled_batch_size = int(reevaluation_summary["pooled_batch_size"])
        reevaluation_json_path = (
            output_dir / f"reevaluation_pooled_{pooled_batch_size}_summary.json"
        )
        reevaluation_json_path.write_text(
            json.dumps(reevaluation_summary, indent=2),
            encoding="utf-8",
        )
        _save_metric_rows_csv(
            path=output_dir / f"reevaluation_pooled_{pooled_batch_size}_metrics.csv",
            rows=list(reevaluation_summary["results"].values()),
        )

    _finish_stage(
        config,
        device=device,
        start_time=experiment_start,
        message="Experiment finished",
    )

    return benchmark_results, initial_cash


@hydra.main(version_base="1.3", config_path="../conf", config_name="european_put_mvp")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)
    _log_progress(config, f"Hydra output dir: {output_dir}")

    tracking_uri = _resolve_tracking_uri(config)
    _log_progress(config, f"MLflow tracking uri: {tracking_uri}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)

    run_name = config.mlflow_run_name or f"seed_{config.seed}"
    mlflow_stage_start = _start_stage(config, f"Starting MLflow run '{run_name}'")
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(
            {
                "hydra.output_dir": str(output_dir),
                "hydra.config_name": HydraConfig.get().job.config_name or "unknown",
            }
        )
        _log_config_to_mlflow(config)

        benchmark_results, initial_cash = run_experiment(config, output_dir=output_dir)

        _log_results_to_mlflow(
            benchmark_results=benchmark_results,
            initial_cash=initial_cash,
        )
        _log_artifacts_to_mlflow(output_dir=output_dir)
    _finish_stage(
        config,
        device=_resolve_device(config.device),
        start_time=mlflow_stage_start,
        message=f"MLflow run '{run_name}' complete",
    )

    table_rows = [
        result.metrics.to_dict() for result in benchmark_results.values()
    ]
    print(tabulate(table_rows, headers="keys", floatfmt=".6f"))
    print(f"Hydra output dir: {output_dir}")
    print(f"MLflow tracking uri: {tracking_uri}")


if __name__ == "__main__":
    main()
