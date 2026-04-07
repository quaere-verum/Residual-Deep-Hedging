from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from tabulate import tabulate
import torch

try:
    from european_put_mvp import (
        ExperimentConfig,
        _concat_hedge_results,
        _config_from_hydra as _base_config_from_hydra,
        _make_control_grid,
        _make_deep_policy,
        _make_market_pricer,
        _make_model,
        _make_risk_measure,
        _resolve_device,
        _save_metrics_csv,
        _save_policy_checkpoint,
        _save_training_curves_json,
        _set_seed,
        _training_kwargs,
    )
except ModuleNotFoundError:
    from experiments.european_put_mvp import (
        ExperimentConfig,
        _concat_hedge_results,
        _config_from_hydra as _base_config_from_hydra,
        _make_control_grid,
        _make_deep_policy,
        _make_market_pricer,
        _make_model,
        _make_risk_measure,
        _resolve_device,
        _save_metrics_csv,
        _save_policy_checkpoint,
        _save_training_curves_json,
        _set_seed,
        _training_kwargs,
    )
from reshedge.evaluation.benchmark import (
    ConstantHedgePolicy,
    evaluate_policy,
    train_and_evaluate_policy,
)
from reshedge.evaluation.metrics import summarize_hedge_result
from reshedge.execution.hedge_result import HedgeResult
from reshedge.execution.hedging_engine import HedgingEngine, StateEnricher
from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.policies.features import StateFeatureBuilder
from reshedge.policies.residual_policy import ResidualPolicy
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.products.down_and_out_european_put import DownAndOutEuropeanPut
from reshedge.simulation.simulation_state import SimulationState


DISCRETE_BARRIER_ADJUSTMENT = 0.5826


@dataclass(frozen=True, slots=True)
class DownAndOutArchitectureConfig:
    objectives: tuple[str, ...]
    architectures: tuple[tuple[int, ...], ...]
    strike: float
    barrier: float
    benchmark_vol_mode: str
    premium_cache_path: str
    premium_num_batches: int
    premium_batch_size: int
    premium_seed: int


def _log(config: ExperimentConfig, message: str) -> None:
    if config.verbose:
        print(message, flush=True)


def _parse_architectures(raw: Any, field_name: str) -> tuple[tuple[int, ...], ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{field_name} must be a list of hidden-size lists.")
    parsed: list[tuple[int, ...]] = []
    for architecture in raw:
        if not isinstance(architecture, list) or not architecture:
            raise ValueError(f"Each {field_name} entry must be a non-empty list.")
        parsed.append(tuple(int(size) for size in architecture))
    return tuple(parsed)


def _config_from_hydra(cfg: DictConfig) -> DownAndOutArchitectureConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_objectives = resolved.get("objectives", ["mse", "entropic"])
    if not isinstance(raw_objectives, list) or not raw_objectives:
        raise ValueError("objectives must be a non-empty list.")
    objectives = tuple(str(value) for value in raw_objectives)
    if any(value not in {"mse", "entropic"} for value in objectives):
        raise ValueError("objectives must be drawn from {'mse', 'entropic'}.")
    benchmark_vol_mode = str(resolved.get("benchmark_vol_mode", "market_implied"))
    if benchmark_vol_mode not in {
        "market_implied",
        "constant_initial_implied_vol",
        "state_variance",
        "constant_initial_vol",
    }:
        raise ValueError(
            "benchmark_vol_mode must be one of "
            "{'market_implied', 'constant_initial_implied_vol', "
            "'state_variance', 'constant_initial_vol'}."
        )
    return DownAndOutArchitectureConfig(
        objectives=objectives,
        architectures=_parse_architectures(resolved["architectures"], "architectures"),
        strike=float(resolved["strike"]),
        barrier=float(resolved["barrier"]),
        benchmark_vol_mode=benchmark_vol_mode,
        premium_cache_path=str(
            resolved.get(
                "premium_cache_path",
                "outputs/premium_cache/down_and_out_european_put.json",
            )
        ),
        premium_num_batches=int(resolved.get("premium_num_batches", 16)),
        premium_batch_size=int(resolved.get("premium_batch_size", 16384)),
        premium_seed=int(resolved.get("premium_seed", 7000)),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _objective_config(
    cfg: DictConfig,
    *,
    objective: str,
    hidden_sizes: tuple[int, ...],
) -> ExperimentConfig:
    payload = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(payload, dict)
    payload["objective"] = objective
    payload["hidden_sizes"] = list(hidden_sizes)
    payload["mlflow_experiment_name"] = (
        f"down_and_out_put_architecture_robustness_{objective}"
    )
    payload["mlflow_run_name"] = "x".join(str(size) for size in hidden_sizes)
    return _base_config_from_hydra(OmegaConf.create(payload))


def _make_product(
    *,
    config: ExperimentConfig,
    strike: float,
    barrier: float,
    device: torch.device,
) -> DownAndOutEuropeanPut:
    return DownAndOutEuropeanPut(
        maturity=config.maturity,
        strike=strike,
        barrier=barrier,
    ).to(device)


def _make_feature_builder(
    *,
    config: ExperimentConfig,
    strike: float,
    device: torch.device,
) -> StateFeatureBuilder:
    return StateFeatureBuilder(
        strike=strike,
        maturity=config.maturity,
        include_log_moneyness=True,
        include_time_to_maturity=(config.deep_policy_architecture != "time_indexed"),
        include_inventory=True,
        include_barrier_alive=True,
        volatility_feature="none",
        bs_observables=("implied_vol", "delta"),
    ).to(device)


def _benchmark_volatility(
    *,
    state: SimulationState,
    config: ExperimentConfig,
    benchmark_config: DownAndOutArchitectureConfig,
    market_pricer,
    bs_pricer: BlackScholesPricer,
    strike: float,
) -> torch.Tensor:
    if state.spot is None:
        raise RuntimeError("state.spot is required for barrier benchmark enrichment.")
    if benchmark_config.benchmark_vol_mode in {"market_implied", "state_variance"}:
        if state.variance is None:
            raise RuntimeError(
                "state.variance is required when benchmark_vol_mode uses state variance."
            )
        if benchmark_config.benchmark_vol_mode == "state_variance":
            return state.variance.to(
                device=state.spot.device,
                dtype=state.spot.dtype,
            ).clamp_min(0.0).sqrt()
        current_time = 0.0 if state.t is None else state.t
        tau = (
            torch.as_tensor(
                config.maturity,
                device=state.spot.device,
                dtype=state.spot.dtype,
            )
            - torch.as_tensor(
                current_time,
                device=state.spot.device,
                dtype=state.spot.dtype,
            )
        ).expand_as(state.spot).clamp_min(0.0)
        variance = state.variance.to(
            device=state.spot.device,
            dtype=state.spot.dtype,
        )
        market_price = market_pricer.european_put_price(
            spot=state.spot,
            variance=variance,
            strike=strike,
            time_to_maturity=tau,
        )
        return bs_pricer.implied_volatility_from_price(
            option_price=market_price,
            option_type="put",
            spot=state.spot,
            strike=strike,
            time_to_maturity=tau,
            initial_volatility=variance.clamp_min(0.0).sqrt(),
            max_iterations=32,
        )
    return torch.full_like(state.spot, config.bs_reference_vol)


def _make_state_enricher(
    *,
    config: ExperimentConfig,
    benchmark_config: DownAndOutArchitectureConfig,
    pricer: BlackScholesPricer,
    market_pricer,
    barrier: float,
    strike: float,
) -> StateEnricher:
    monitoring_dt = 1.0 / float(config.annual_hedge_frequency or config.resolved_n_hedge_dates)

    def enrich(state: SimulationState) -> SimulationState:
        if state.spot is None:
            raise RuntimeError("state.spot is required for barrier benchmark enrichment.")
        if state.barrier_alive is None:
            raise RuntimeError(
                "state.barrier_alive is required for barrier benchmark enrichment."
            )

        sigma = _benchmark_volatility(
            state=state,
            config=config,
            benchmark_config=benchmark_config,
            market_pricer=market_pricer,
            bs_pricer=pricer,
            strike=strike,
        )
        adjusted_barrier = torch.as_tensor(
            barrier,
            device=state.spot.device,
            dtype=state.spot.dtype,
        ) * torch.exp(
            -DISCRETE_BARRIER_ADJUSTMENT
            * sigma
            * math.sqrt(monitoring_dt)
        )
        current_time = 0.0 if state.t is None else state.t
        tau = (
            torch.as_tensor(
                config.maturity,
                device=state.spot.device,
                dtype=state.spot.dtype,
            )
            - torch.as_tensor(
                current_time,
                device=state.spot.device,
                dtype=state.spot.dtype,
            )
        ).expand_as(state.spot).clamp_min(0.0)

        observables = pricer.down_and_out_put_observables(
            spot=state.spot,
            strike=strike,
            barrier=adjusted_barrier,
            time_to_maturity=tau,
            volatility=sigma,
        )
        alive = state.barrier_alive.to(device=state.spot.device)
        zeros = torch.zeros_like(state.spot)
        state.bs_implied_vol = sigma
        state.bs_price = torch.where(alive, observables.price, zeros)
        state.bs_delta = torch.where(alive, observables.delta, zeros)
        state.bs_gamma = None
        state.bs_vega = None
        return state

    return enrich


def _premium_cache_key(
    *,
    config: ExperimentConfig,
    benchmark_config: DownAndOutArchitectureConfig,
) -> str:
    payload = {
        "spot": config.spot,
        "strike": benchmark_config.strike,
        "barrier": benchmark_config.barrier,
        "maturity": config.maturity,
        "annual_hedge_frequency": config.annual_hedge_frequency,
        "outer_mu": config.outer_mu,
        "outer_v0": config.outer_v0,
        "outer_kappa": config.outer_kappa,
        "outer_theta": config.outer_theta,
        "outer_vol_of_vol": config.outer_vol_of_vol,
        "outer_rho": config.outer_rho,
        "premium_num_batches": benchmark_config.premium_num_batches,
        "premium_batch_size": benchmark_config.premium_batch_size,
        "premium_seed": benchmark_config.premium_seed,
    }
    return json.dumps(payload, sort_keys=True)


def _load_or_estimate_initial_cash(
    *,
    config: ExperimentConfig,
    benchmark_config: DownAndOutArchitectureConfig,
    device: torch.device,
    control_grid,
    project_root: Path,
) -> dict[str, Any]:
    cache_path = Path(benchmark_config.premium_cache_path)
    if not cache_path.is_absolute():
        cache_path = (project_root / cache_path).resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache = {}

    cache_key = _premium_cache_key(config=config, benchmark_config=benchmark_config)
    if cache_key in cache:
        _log(
            config,
            "Reusing cached initial premium "
            f"{cache[cache_key]['initial_cash']:.6f} "
            f"(stderr={cache[cache_key]['premium_std_error']:.6f}, "
            f"paths={cache[cache_key]['estimated_num_paths']})",
        )
        return cache[cache_key]

    product = _make_product(
        config=config,
        strike=benchmark_config.strike,
        barrier=benchmark_config.barrier,
        device=device,
    )
    model = _make_model(config, device)
    master_grid = control_grid.merge(product.get_timegrid())
    model.bind(master_grid)
    product.bind(master_grid)

    total_paths = 0
    payoff_sum = 0.0
    payoff_sq_sum = 0.0
    hit_sum = 0.0
    for batch_idx in range(benchmark_config.premium_num_batches):
        generator = torch.Generator(device=device.type).manual_seed(
            benchmark_config.premium_seed + batch_idx
        )
        simulation = model.simulate(
            batch_size=benchmark_config.premium_batch_size,
            generator=generator,
        )
        payoff = product.compute_payoff(simulation)
        hit = (
            simulation.spot.amin(dim=1)
            <= benchmark_config.barrier
        ).to(dtype=payoff.dtype)
        total_paths += int(payoff.numel())
        payoff_sum += float(payoff.sum().item())
        payoff_sq_sum += float(payoff.square().sum().item())
        hit_sum += float(hit.sum().item())

    mean_payoff = payoff_sum / total_paths
    second_moment = payoff_sq_sum / total_paths
    variance = max(second_moment - mean_payoff**2, 0.0)
    std_error = math.sqrt(variance / total_paths)
    record = {
        "initial_cash": mean_payoff,
        "premium_std_error": std_error,
        "estimated_num_paths": total_paths,
        "barrier_hit_rate": hit_sum / total_paths,
    }
    _log(
        config,
        "Estimated initial premium "
        f"{mean_payoff:.6f} (stderr={std_error:.6f}, "
        f"paths={total_paths}, hit_rate={record['barrier_hit_rate']:.4f})",
    )
    cache[cache_key] = record
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return record


def _run_pooled_reevaluation(
    *,
    config: ExperimentConfig,
    benchmark_config: DownAndOutArchitectureConfig,
    device: torch.device,
    control_grid,
    risk_measure,
    engines: dict[str, HedgingEngine],
) -> tuple[dict[str, Any] | None, dict[str, HedgeResult]]:
    if config.reevaluation_num_batches <= 0:
        return None, {}

    product = _make_product(
        config=config,
        strike=benchmark_config.strike,
        barrier=benchmark_config.barrier,
        device=device,
    )
    pooled_hedge_results: dict[str, list[HedgeResult]] = {name: [] for name in engines}
    per_seed_results: list[dict[str, Any]] = []
    batch_size = config.reevaluation_batch_size or config.eval_batch_size

    for engine in engines.values():
        engine.bind(control_grid)
        engine.policy.eval()

    for batch_idx in range(config.reevaluation_num_batches):
        seed = config.seed + config.reevaluation_seed_offset + batch_idx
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

    pooled_results = {
        name: _concat_hedge_results(results) for name, results in pooled_hedge_results.items()
    }
    pooled_metrics = {
        name: summarize_hedge_result(
            policy_name=name,
            hedge_result=result,
            risk_measure=risk_measure,
        ).to_dict()
        for name, result in pooled_results.items()
    }
    summary = {
        "pooled_batch_size": batch_size * config.reevaluation_num_batches,
        "batch_size_per_seed": batch_size,
        "results": pooled_metrics,
        "per_seed_results": per_seed_results,
    }
    return summary, pooled_results


def _save_summary_json(
    *,
    path: Path,
    config: ExperimentConfig,
    benchmark_config: DownAndOutArchitectureConfig,
    benchmark_results: dict[str, Any],
    initial_cash_info: dict[str, Any],
    objective: str,
    architecture: tuple[int, ...],
) -> None:
    payload = {
        "config": asdict(config),
        "product": {
            "type": "down_and_out_european_put",
            "strike": benchmark_config.strike,
            "barrier": benchmark_config.barrier,
            "objective": objective,
            "architecture": list(architecture),
            "benchmark_vol_mode": benchmark_config.benchmark_vol_mode,
        },
        "initial_cash_info": initial_cash_info,
        "results": {name: result.to_dict() for name, result in benchmark_results.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _evaluate_architecture(
    *,
    cfg: DictConfig,
    benchmark_config: DownAndOutArchitectureConfig,
    objective: str,
    architecture: tuple[int, ...],
    output_dir: Path,
    project_root: Path,
) -> dict[str, Any]:
    config = _objective_config(cfg, objective=objective, hidden_sizes=architecture)
    if config.deep_pretraining_iterations > 0:
        raise ValueError(
            "down_and_out_put_architecture_robustness does not support deep pretraining."
        )
    if config.deep_init_checkpoint_path is not None:
        raise ValueError(
            "down_and_out_put_architecture_robustness does not support checkpoint initialization."
        )

    checkpoints_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(config.device)
    _set_seed(config.seed)
    arch_label = "x".join(str(size) for size in architecture)
    _log(
        config,
        f"Starting {objective} architecture {arch_label}",
    )

    product = _make_product(
        config=config,
        strike=benchmark_config.strike,
        barrier=benchmark_config.barrier,
        device=device,
    )
    black_scholes_pricer = BlackScholesPricer(
        volatility=config.bs_reference_vol,
        risk_free_rate=config.risk_free_rate,
    ).to(device)
    market_pricer = _make_market_pricer(config, device)
    risk_measure = _make_risk_measure(config, device=device)
    control_grid = _make_control_grid(config, device)
    initial_cash_info = _load_or_estimate_initial_cash(
        config=config,
        benchmark_config=benchmark_config,
        device=device,
        control_grid=control_grid,
        project_root=project_root,
    )
    initial_cash = float(initial_cash_info["initial_cash"])
    _log(
        config,
        f"Initial cash for {objective} {arch_label}: {initial_cash:.6f}",
    )

    deep_feature_builder = _make_feature_builder(
        config=config,
        strike=benchmark_config.strike,
        device=device,
    )
    residual_feature_builder = _make_feature_builder(
        config=config,
        strike=benchmark_config.strike,
        device=device,
    )
    state_enricher = _make_state_enricher(
        config=config,
        benchmark_config=benchmark_config,
        pricer=black_scholes_pricer,
        market_pricer=market_pricer,
        barrier=benchmark_config.barrier,
        strike=benchmark_config.strike,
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

    benchmark_results: dict[str, Any] = {}
    no_hedge_engine = HedgingEngine(
        product=_make_product(
            config=config,
            strike=benchmark_config.strike,
            barrier=benchmark_config.barrier,
            device=device,
        ),
        policy=ConstantHedgePolicy(0.0).to(device),
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=None,
    )
    benchmark_results["no_hedge"] = evaluate_policy(
        policy_name="no_hedge",
        engine=no_hedge_engine,
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )
    _log(
        config,
        f"{objective} {arch_label} no_hedge risk={benchmark_results['no_hedge'].metrics.risk:.6f}",
    )

    bs_delta_engine = HedgingEngine(
        product=_make_product(
            config=config,
            strike=benchmark_config.strike,
            barrier=benchmark_config.barrier,
            device=device,
        ),
        policy=BSDeltaPolicy().to(device),
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=state_enricher,
    )
    benchmark_results["bs_delta"] = evaluate_policy(
        policy_name="bs_delta",
        engine=bs_delta_engine,
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )
    _log(
        config,
        f"{objective} {arch_label} bs_delta risk={benchmark_results['bs_delta'].metrics.risk:.6f}",
    )

    _set_seed(config.seed + 1)
    deep_policy = _make_deep_policy(
        config,
        feature_builder=deep_feature_builder,
        control_grid=control_grid,
        device=device,
    )
    deep_engine = HedgingEngine(
        product=_make_product(
            config=config,
            strike=benchmark_config.strike,
            barrier=benchmark_config.barrier,
            device=device,
        ),
        policy=deep_policy,
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=state_enricher,
    )
    benchmark_results["deep"] = train_and_evaluate_policy(
        policy_name="deep",
        model=_make_model(config, device),
        engine=deep_engine,
        control_grid=control_grid,
        risk_measure=risk_measure,
        optimizer=torch.optim.Adam(deep_policy.parameters(), lr=config.learning_rate),
        evaluation_simulation=evaluation_simulation,
        training_kwargs=_training_kwargs(config),
    )
    _log(
        config,
        f"{objective} {arch_label} deep risk={benchmark_results['deep'].metrics.risk:.6f}, "
        f"best_val={benchmark_results['deep'].training_summary.best_val_loss:.6f}, "
        f"best_iter={benchmark_results['deep'].training_summary.best_iteration}",
    )
    _save_policy_checkpoint(
        path=checkpoints_dir / "deep.pt",
        policy_name="deep",
        policy=deep_policy,
        config=config,
        metrics=benchmark_results["deep"].metrics.to_dict(),
    )

    _set_seed(config.seed + 2)
    residual_policy = ResidualPolicy(
        benchmark_policy=BSDeltaPolicy().to(device),
        feature_builder=residual_feature_builder,
        hidden_sizes=config.hidden_sizes,
        zero_init_output=True,
    ).to(device)
    residual_engine = HedgingEngine(
        product=_make_product(
            config=config,
            strike=benchmark_config.strike,
            barrier=benchmark_config.barrier,
            device=device,
        ),
        policy=residual_policy,
        initial_cash=initial_cash,
        transaction_cost_rate=config.transaction_cost_rate,
        max_abs_position=config.max_abs_position,
        state_enricher=state_enricher,
    )
    benchmark_results["residual"] = train_and_evaluate_policy(
        policy_name="residual",
        model=_make_model(config, device),
        engine=residual_engine,
        control_grid=control_grid,
        risk_measure=risk_measure,
        optimizer=torch.optim.Adam(
            residual_policy.parameters(),
            lr=config.learning_rate,
        ),
        evaluation_simulation=evaluation_simulation,
        training_kwargs=_training_kwargs(config),
    )
    _log(
        config,
        f"{objective} {arch_label} residual risk={benchmark_results['residual'].metrics.risk:.6f}, "
        f"best_val={benchmark_results['residual'].training_summary.best_val_loss:.6f}, "
        f"best_iter={benchmark_results['residual'].training_summary.best_iteration}",
    )
    _save_policy_checkpoint(
        path=checkpoints_dir / "residual.pt",
        policy_name="residual",
        policy=residual_policy,
        config=config,
        metrics=benchmark_results["residual"].metrics.to_dict(),
    )

    _save_metrics_csv(path=output_dir / "metrics.csv", benchmark_results=benchmark_results)
    _save_summary_json(
        path=output_dir / "summary.json",
        config=config,
        benchmark_config=benchmark_config,
        benchmark_results=benchmark_results,
        initial_cash_info=initial_cash_info,
        objective=objective,
        architecture=architecture,
    )
    _save_training_curves_json(
        path=output_dir / "training_curves.json",
        benchmark_results=benchmark_results,
    )

    reevaluation_summary, _ = _run_pooled_reevaluation(
        config=config,
        benchmark_config=benchmark_config,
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
    metrics_source = "in_sample"
    reevaluation_results: dict[str, Any]
    if reevaluation_summary is not None:
        pooled_batch_size = int(reevaluation_summary["pooled_batch_size"])
        (output_dir / f"reevaluation_pooled_{pooled_batch_size}_summary.json").write_text(
            json.dumps(reevaluation_summary, indent=2),
            encoding="utf-8",
        )
        reevaluation_results = reevaluation_summary["results"]
        metrics_source = "reevaluation"
        _log(
            config,
            f"{objective} {arch_label} reevaluation complete "
            f"(pooled_batch_size={reevaluation_summary['pooled_batch_size']})",
        )
    else:
        reevaluation_results = {
            name: result.metrics.to_dict() for name, result in benchmark_results.items()
        }

    bs_risk = float(reevaluation_results["bs_delta"]["risk"])
    deep_risk = float(reevaluation_results["deep"]["risk"])
    residual_risk = float(reevaluation_results["residual"]["risk"])
    _log(
        config,
        f"Finished {objective} architecture {arch_label}: "
        f"bs={bs_risk:.6f}, deep={deep_risk:.6f}, residual={residual_risk:.6f}",
    )
    return {
        "objective": objective,
        "architecture": "x".join(str(size) for size in architecture),
        "metric_source": metrics_source,
        "bs_risk": bs_risk,
        "deep_risk": deep_risk,
        "residual_risk": residual_risk,
        "deep_improvement_vs_bs": bs_risk - deep_risk,
        "residual_improvement_vs_bs": bs_risk - residual_risk,
        "residual_minus_deep_risk": residual_risk - deep_risk,
        "deep_turnover": float(reevaluation_results["deep"]["turnover"]),
        "residual_turnover": float(reevaluation_results["residual"]["turnover"]),
        "deep_cost": float(reevaluation_results["deep"]["mean_transaction_cost"]),
        "residual_cost": float(reevaluation_results["residual"]["mean_transaction_cost"]),
        "initial_cash": initial_cash,
        "premium_std_error": float(initial_cash_info["premium_std_error"]),
        "premium_num_paths": int(initial_cash_info["estimated_num_paths"]),
        "barrier_hit_rate": float(initial_cash_info["barrier_hit_rate"]),
    }


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="down_and_out_put_architecture_robustness",
)
def main(cfg: DictConfig) -> None:
    benchmark_config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)
    project_root = Path(__file__).resolve().parents[1]

    summary_rows = []
    for objective in benchmark_config.objectives:
        for architecture in benchmark_config.architectures:
            run_dir = (
                output_root
                / "runs"
                / objective
                / "architecture"
                / "x".join(str(size) for size in architecture)
            )
            summary_rows.append(
                _evaluate_architecture(
                    cfg=cfg,
                    benchmark_config=benchmark_config,
                    objective=objective,
                    architecture=architecture,
                    output_dir=run_dir,
                    project_root=project_root,
                )
            )
            print("", flush=True)

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_root / "architecture_robustness_summary.csv", index=False)

    print(f"Down-and-out architecture output dir: {output_root}")
    print()
    print(
        tabulate(
            summary_frame.to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
