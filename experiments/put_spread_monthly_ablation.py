from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import numpy as np
import pandas as pd
from tabulate import tabulate
import torch

from european_put_mvp import (
    ExperimentConfig,
    _concat_hedge_results,
    _config_from_hydra as _base_config_from_hydra,
    _make_black_scholes_pricer,
    _make_control_grid,
    _make_deep_policy,
    _make_feature_builder,
    _make_market_pricer,
    _make_model,
    _make_risk_measure,
    _merge_required_observables,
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
from reshedge.policies.residual_policy import ResidualPolicy
from reshedge.products.european_put_spread import EuropeanPutSpread
from reshedge.simulation.simulation_state import SimulationState


@dataclass(frozen=True, slots=True)
class PutSpreadMonthlyConfig:
    objectives: tuple[str, ...]
    reference_strike: float
    lower_strike: float
    upper_strike: float
    diagnostic_num_batches: int
    diagnostic_batch_size: int
    diagnostic_seed_offset: int


def _config_from_hydra(cfg: DictConfig) -> PutSpreadMonthlyConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_objectives = resolved.get("objectives", ["mse", "entropic"])
    if not isinstance(raw_objectives, list) or not raw_objectives:
        raise ValueError("objectives must be a non-empty list.")
    objectives = tuple(str(value) for value in raw_objectives)
    if any(value not in {"mse", "entropic"} for value in objectives):
        raise ValueError("objectives must be drawn from {'mse', 'entropic'}.")

    reference_strike = float(resolved.get("reference_strike", 100.0))
    lower_strike = float(resolved["lower_strike"])
    upper_strike = float(resolved["upper_strike"])
    if reference_strike <= 0.0:
        raise ValueError("reference_strike must be strictly positive.")
    if upper_strike <= lower_strike:
        raise ValueError("upper_strike must be strictly greater than lower_strike.")

    return PutSpreadMonthlyConfig(
        objectives=objectives,
        reference_strike=reference_strike,
        lower_strike=lower_strike,
        upper_strike=upper_strike,
        diagnostic_num_batches=int(resolved.get("diagnostic_num_batches", 4)),
        diagnostic_batch_size=int(resolved.get("diagnostic_batch_size", 8192)),
        diagnostic_seed_offset=int(resolved.get("diagnostic_seed_offset", 30000)),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _objective_config(cfg: DictConfig, *, objective: str, reference_strike: float) -> ExperimentConfig:
    payload = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(payload, dict)
    payload["objective"] = objective
    payload["strike"] = reference_strike
    payload["mlflow_experiment_name"] = f"put_spread_monthly_ablation_{objective}"
    payload["mlflow_run_name"] = f"put_spread_monthly_{objective}"
    return _base_config_from_hydra(OmegaConf.create(payload))


def _make_product(
    *,
    config: PutSpreadMonthlyConfig,
    maturity: float,
    device: torch.device,
) -> EuropeanPutSpread:
    return EuropeanPutSpread(
        maturity=maturity,
        lower_strike=config.lower_strike,
        upper_strike=config.upper_strike,
    ).to(device)


def _weighted_average_implied_vol(
    high_iv: torch.Tensor,
    low_iv: torch.Tensor,
    high_vega: torch.Tensor,
    low_vega: torch.Tensor,
) -> torch.Tensor:
    high_weight = high_vega.abs()
    low_weight = low_vega.abs()
    total_weight = high_weight + low_weight
    simple_average = 0.5 * (high_iv + low_iv)
    weighted_average = (high_weight * high_iv + low_weight * low_iv) / total_weight.clamp_min(1e-12)
    return torch.where(total_weight > 1e-12, weighted_average, simple_average)


def _make_market_implied_state_enricher(
    *,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    black_scholes_pricer,
    market_pricer,
    required_observables: tuple[str, ...],
) -> StateEnricher:
    needs_market_price = len(required_observables) > 0
    needs_implied_vol = any(
        observable in {"implied_vol", "delta", "gamma", "vega"} for observable in required_observables
    )

    def enrich(state: SimulationState) -> SimulationState:
        if not required_observables:
            return state
        if state.spot is None or state.variance is None:
            raise RuntimeError("state.spot and state.variance are required for spread enrichment.")

        current_time = 0.0 if state.t is None else state.t
        tau = (
            torch.as_tensor(base_config.maturity, device=state.spot.device, dtype=state.spot.dtype)
            - torch.as_tensor(current_time, device=state.spot.device, dtype=state.spot.dtype)
        ).expand_as(state.spot).clamp_min(0.0)
        variance = state.variance.to(device=state.spot.device, dtype=state.spot.dtype)

        high_market_price = None
        low_market_price = None
        if needs_market_price:
            high_market_price = market_pricer.european_put_price(
                spot=state.spot,
                variance=variance,
                strike=monthly_config.upper_strike,
                time_to_maturity=tau,
            )
            low_market_price = market_pricer.european_put_price(
                spot=state.spot,
                variance=variance,
                strike=monthly_config.lower_strike,
                time_to_maturity=tau,
            )

        high_obs = None
        low_obs = None
        spread_implied_vol = None
        if needs_implied_vol:
            assert high_market_price is not None and low_market_price is not None
            initial_volatility = variance.clamp_min(0.0).sqrt()
            high_iv = black_scholes_pricer.implied_volatility_from_price(
                option_price=high_market_price,
                option_type="put",
                spot=state.spot,
                strike=monthly_config.upper_strike,
                time_to_maturity=tau,
                initial_volatility=initial_volatility,
                max_iterations=32,
            )
            low_iv = black_scholes_pricer.implied_volatility_from_price(
                option_price=low_market_price,
                option_type="put",
                spot=state.spot,
                strike=monthly_config.lower_strike,
                time_to_maturity=tau,
                initial_volatility=initial_volatility,
                max_iterations=32,
            )
            high_obs = black_scholes_pricer.european_put_observables(
                spot=state.spot,
                strike=monthly_config.upper_strike,
                time_to_maturity=tau,
                volatility=high_iv,
            )
            low_obs = black_scholes_pricer.european_put_observables(
                spot=state.spot,
                strike=monthly_config.lower_strike,
                time_to_maturity=tau,
                volatility=low_iv,
            )
            spread_implied_vol = _weighted_average_implied_vol(high_iv, low_iv, high_obs.vega, low_obs.vega)

        if "implied_vol" in required_observables:
            state.bs_implied_vol = spread_implied_vol
        if "price" in required_observables:
            assert high_market_price is not None and low_market_price is not None
            state.bs_price = high_market_price - low_market_price
        if "delta" in required_observables:
            assert high_obs is not None and low_obs is not None
            state.bs_delta = high_obs.delta - low_obs.delta
        if "gamma" in required_observables:
            assert high_obs is not None and low_obs is not None
            state.bs_gamma = high_obs.gamma - low_obs.gamma
        if "vega" in required_observables:
            assert high_obs is not None and low_obs is not None
            state.bs_vega = high_obs.vega - low_obs.vega
        return state

    return enrich


def _make_constant_initial_state_enricher(
    *,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    black_scholes_pricer,
    market_pricer,
    device: torch.device,
    required_observables: tuple[str, ...],
) -> StateEnricher:
    initial_spot = torch.tensor([base_config.spot], device=device, dtype=torch.float32)
    initial_variance = torch.tensor([base_config.outer_v0], device=device, dtype=torch.float32)
    initial_tau = torch.tensor([base_config.maturity], device=device, dtype=torch.float32)
    high_market_price = market_pricer.european_put_price(
        spot=initial_spot,
        variance=initial_variance,
        strike=monthly_config.upper_strike,
        time_to_maturity=initial_tau,
    )
    low_market_price = market_pricer.european_put_price(
        spot=initial_spot,
        variance=initial_variance,
        strike=monthly_config.lower_strike,
        time_to_maturity=initial_tau,
    )
    initial_volatility = initial_variance.sqrt()
    high_constant_iv = black_scholes_pricer.implied_volatility_from_price(
        option_price=high_market_price,
        option_type="put",
        spot=initial_spot,
        strike=monthly_config.upper_strike,
        time_to_maturity=initial_tau,
        initial_volatility=initial_volatility,
        max_iterations=32,
    )
    low_constant_iv = black_scholes_pricer.implied_volatility_from_price(
        option_price=low_market_price,
        option_type="put",
        spot=initial_spot,
        strike=monthly_config.lower_strike,
        time_to_maturity=initial_tau,
        initial_volatility=initial_volatility,
        max_iterations=32,
    )

    def enrich(state: SimulationState) -> SimulationState:
        if not required_observables:
            return state
        if state.spot is None:
            raise RuntimeError("state.spot is required for spread enrichment.")

        current_time = 0.0 if state.t is None else state.t
        tau = (
            torch.as_tensor(base_config.maturity, device=state.spot.device, dtype=state.spot.dtype)
            - torch.as_tensor(current_time, device=state.spot.device, dtype=state.spot.dtype)
        ).expand_as(state.spot).clamp_min(0.0)
        high_iv = high_constant_iv.to(device=state.spot.device, dtype=state.spot.dtype).expand_as(state.spot)
        low_iv = low_constant_iv.to(device=state.spot.device, dtype=state.spot.dtype).expand_as(state.spot)
        high_obs = black_scholes_pricer.european_put_observables(
            spot=state.spot,
            strike=monthly_config.upper_strike,
            time_to_maturity=tau,
            volatility=high_iv,
        )
        low_obs = black_scholes_pricer.european_put_observables(
            spot=state.spot,
            strike=monthly_config.lower_strike,
            time_to_maturity=tau,
            volatility=low_iv,
        )
        spread_implied_vol = _weighted_average_implied_vol(high_iv, low_iv, high_obs.vega, low_obs.vega)

        if "implied_vol" in required_observables:
            state.bs_implied_vol = spread_implied_vol
        if "price" in required_observables:
            state.bs_price = high_obs.price - low_obs.price
        if "delta" in required_observables:
            state.bs_delta = high_obs.delta - low_obs.delta
        if "gamma" in required_observables:
            state.bs_gamma = high_obs.gamma - low_obs.gamma
        if "vega" in required_observables:
            state.bs_vega = high_obs.vega - low_obs.vega
        return state

    return enrich


def _make_state_enricher(
    *,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    black_scholes_pricer,
    market_pricer,
    device: torch.device,
    required_observables: tuple[str, ...],
) -> StateEnricher:
    if base_config.bs_observation_mode == "market_implied":
        return _make_market_implied_state_enricher(
            base_config=base_config,
            monthly_config=monthly_config,
            black_scholes_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            required_observables=required_observables,
        )
    if base_config.bs_observation_mode == "constant_initial_implied_vol":
        return _make_constant_initial_state_enricher(
            base_config=base_config,
            monthly_config=monthly_config,
            black_scholes_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            device=device,
            required_observables=required_observables,
        )
    raise ValueError(f"Unsupported bs_observation_mode: {base_config.bs_observation_mode}")


def _initial_market_cash(
    *,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    market_pricer,
    device: torch.device,
) -> float:
    spot = torch.tensor([base_config.spot], device=device, dtype=torch.float32)
    variance = torch.tensor([base_config.outer_v0], device=device, dtype=torch.float32)
    tau = torch.tensor([base_config.maturity], device=device, dtype=torch.float32)
    upper_price = market_pricer.european_put_price(
        spot=spot,
        variance=variance,
        strike=monthly_config.upper_strike,
        time_to_maturity=tau,
    )
    lower_price = market_pricer.european_put_price(
        spot=spot,
        variance=variance,
        strike=monthly_config.lower_strike,
        time_to_maturity=tau,
    )
    return float((upper_price - lower_price).item())


def _save_summary_json(
    *,
    path: Path,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    benchmark_results: dict[str, Any],
    initial_cash: float,
    objective: str,
) -> None:
    payload = {
        "config": asdict(base_config),
        "product": {
            "type": "european_put_spread",
            "reference_strike": monthly_config.reference_strike,
            "lower_strike": monthly_config.lower_strike,
            "upper_strike": monthly_config.upper_strike,
            "objective": objective,
        },
        "initial_cash": initial_cash,
        "results": {name: result.to_dict() for name, result in benchmark_results.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _tail_mean(values: torch.Tensor, quantile: float) -> float:
    cutoff = torch.quantile(values, quantile)
    tail = values[values <= cutoff]
    return float(tail.mean().item())


def _run_pooled_reevaluation(
    *,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    device: torch.device,
    control_grid,
    risk_measure,
    engines: dict[str, HedgingEngine],
) -> tuple[dict[str, Any] | None, dict[str, HedgeResult]]:
    if base_config.reevaluation_num_batches <= 0:
        return None, {}

    product = _make_product(config=monthly_config, maturity=base_config.maturity, device=device)
    pooled_hedge_results: dict[str, list[HedgeResult]] = {name: [] for name in engines}
    per_seed_results: list[dict[str, Any]] = []
    batch_size = base_config.reevaluation_batch_size or base_config.eval_batch_size

    for engine in engines.values():
        engine.bind(control_grid)
        engine.policy.eval()

    for batch_idx in range(base_config.reevaluation_num_batches):
        seed = base_config.seed + base_config.reevaluation_seed_offset + batch_idx
        evaluation_model = _make_model(base_config, device)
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
        "pooled_batch_size": batch_size * base_config.reevaluation_num_batches,
        "batch_size_per_seed": batch_size,
        "results": pooled_metrics,
        "per_seed_results": per_seed_results,
    }
    return summary, pooled_results


def _feature_names(feature_builder) -> list[str]:
    names: list[str] = []
    if feature_builder.include_log_moneyness:
        names.append("log_moneyness")
    if feature_builder.include_time_to_maturity:
        names.append("time_to_maturity")
    if feature_builder.include_inventory:
        names.append("inventory")
    if feature_builder.volatility_feature == "variance":
        names.append("sqrt_variance")
    elif feature_builder.volatility_feature == "realized_vol":
        names.append("realized_vol")
    mapping = {
        "implied_vol": "implied_vol",
        "price": "bs_price",
        "delta": "bs_delta",
        "gamma": "bs_gamma",
        "vega": "bs_vega",
    }
    for observable in feature_builder.bs_observables:
        names.append(mapping[observable])
    return names


def _fit_linear_r2(frame: pd.DataFrame, *, response: str, predictors: list[str]) -> float:
    matrix = frame[predictors + [response]].dropna()
    if matrix.empty:
        return float("nan")
    x = matrix[predictors].to_numpy(dtype=float)
    y = matrix[response].to_numpy(dtype=float)
    design = np.column_stack([np.ones(x.shape[0]), x])
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot


def _univariate_explanatory_power(
    frame: pd.DataFrame,
    *,
    response: str,
    predictors: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for predictor in predictors:
        matrix = frame[[predictor, response]].dropna()
        if matrix.empty:
            continue
        x = matrix[predictor].to_numpy(dtype=float)
        y = matrix[response].to_numpy(dtype=float)
        design = np.column_stack([np.ones(x.shape[0]), x])
        coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        fitted = design @ coefficients
        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        correlation = (
            0.0 if np.std(x) < 1e-12 or np.std(y) < 1e-12 else float(np.corrcoef(x, y)[0, 1])
        )
        rows.append(
            {
                "predictor": predictor,
                "r2": 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot,
                "correlation": correlation,
            }
        )
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


def _collect_on_policy_correction_frame(
    *,
    base_config: ExperimentConfig,
    monthly_config: PutSpreadMonthlyConfig,
    device: torch.device,
    control_grid,
    feature_builder,
    policy,
    correction_fn,
    state_enricher,
    diagnostic_num_batches: int,
    diagnostic_batch_size: int,
    diagnostic_seed_offset: int,
) -> pd.DataFrame:
    product = _make_product(config=monthly_config, maturity=base_config.maturity, device=device)
    master_grid = control_grid.merge(product.get_timegrid())
    decision_indices = master_grid.find_times_in_grid(control_grid.time_grid)
    feature_names = _feature_names(feature_builder)
    rows: list[pd.DataFrame] = []

    for batch_idx in range(diagnostic_num_batches):
        seed = base_config.seed + diagnostic_seed_offset + batch_idx
        model = _make_model(base_config, device)
        model.bind(master_grid)
        generator = torch.Generator(device=device.type).manual_seed(seed)
        simulation = model.simulate(batch_size=diagnostic_batch_size, generator=generator)
        if simulation.variance is None:
            raise RuntimeError("simulation.variance is required for diagnostics.")

        current_inventory = torch.zeros((simulation.spot.shape[0],), device=device, dtype=simulation.spot.dtype)
        with torch.no_grad():
            for decision_idx, time_value in enumerate(control_grid.time_grid):
                grid_index = int(decision_indices[decision_idx].item())
                t = float(time_value.item())
                t_prev = float(control_grid.time_grid[decision_idx - 1].item()) if decision_idx > 0 else t
                t_next = (
                    float(control_grid.time_grid[decision_idx + 1].item())
                    if decision_idx + 1 < control_grid.time_grid.numel()
                    else base_config.maturity
                )
                previous_grid_index = int(decision_indices[decision_idx - 1].item()) if decision_idx > 0 else grid_index
                spot_t = simulation.spot[:, grid_index]
                previous_spot = simulation.spot[:, previous_grid_index]
                log_return = torch.zeros_like(spot_t)
                if decision_idx > 0:
                    log_return = torch.log(spot_t / previous_spot)

                state = SimulationState(
                    spot=spot_t,
                    spot_previous=previous_spot,
                    variance=simulation.variance[:, grid_index],
                    short_rate=(simulation.short_rate[:, grid_index] if simulation.short_rate is not None else None),
                    quoted_surface=(simulation.quoted_surface.at_time(grid_index) if simulation.quoted_surface is not None else None),
                    inventory=current_inventory,
                    log_return=log_return,
                    t_prev=t_prev,
                    t=t,
                    t_next=t_next,
                )
                maybe_state = state_enricher(state)
                if maybe_state is not None:
                    state = maybe_state
                if state.bs_delta is None:
                    raise RuntimeError("state.bs_delta is required for diagnostics.")

                features = feature_builder.build(state)
                correction = correction_fn(state)
                target_inventory = policy(state)
                frame = pd.DataFrame(
                    {
                        "t": np.full(spot_t.shape[0], t, dtype=float),
                        "time_to_maturity": np.full(spot_t.shape[0], base_config.maturity - t, dtype=float),
                        "spot": spot_t.detach().cpu().numpy(),
                        "log_moneyness": torch.log(spot_t / monthly_config.reference_strike).detach().cpu().numpy(),
                        "inventory": current_inventory.detach().cpu().numpy(),
                        "implied_vol": state.bs_implied_vol.detach().cpu().numpy() if state.bs_implied_vol is not None else np.full(spot_t.shape[0], np.nan, dtype=float),
                        "bs_delta": state.bs_delta.detach().cpu().numpy(),
                        "bs_gamma": state.bs_gamma.detach().cpu().numpy() if state.bs_gamma is not None else np.full(spot_t.shape[0], np.nan, dtype=float),
                        "bs_vega": state.bs_vega.detach().cpu().numpy() if state.bs_vega is not None else np.full(spot_t.shape[0], np.nan, dtype=float),
                        "correction": correction.detach().cpu().numpy(),
                        "trade_to_target": (target_inventory - current_inventory).detach().cpu().numpy(),
                    }
                )
                feature_array = features.detach().cpu().numpy()
                for feature_idx, feature_name in enumerate(feature_names):
                    frame[feature_name] = feature_array[:, feature_idx]
                rows.append(frame)
                current_inventory = target_inventory.detach()

    return pd.concat(rows, ignore_index=True)


def _correction_summary(
    *,
    frame: pd.DataFrame,
    output_dir: Path,
    label: str,
) -> dict[str, Any]:
    frame.to_csv(output_dir / f"{label}_on_policy_feature_frame.csv", index=False)
    predictors = [
        column
        for column in ("log_moneyness", "time_to_maturity", "inventory", "sqrt_variance", "realized_vol", "implied_vol", "bs_price", "bs_delta", "bs_gamma", "bs_vega")
        if column in frame.columns
    ]
    univariate = _univariate_explanatory_power(frame, response="correction", predictors=predictors)
    univariate.to_csv(output_dir / f"{label}_univariate_explanatory_power.csv", index=False)
    return {
        "mean_abs_correction": float(np.abs(frame["correction"]).mean()),
        "top_features": ", ".join(
            f"{row.predictor} ({row.r2:.3f})" for row in univariate.head(3).itertuples(index=False)
        ),
        "full_linear_r2": _fit_linear_r2(frame, response="correction", predictors=predictors),
    }


def _evaluate_objective(
    *,
    objective: str,
    cfg: DictConfig,
    monthly_config: PutSpreadMonthlyConfig,
    root_output_dir: Path,
) -> dict[str, Any]:
    base_config = _objective_config(cfg, objective=objective, reference_strike=monthly_config.reference_strike)
    if base_config.deep_pretraining_iterations > 0:
        raise ValueError("put_spread_monthly_ablation does not support deep pretraining.")
    if base_config.deep_init_checkpoint_path is not None:
        raise ValueError("put_spread_monthly_ablation does not support checkpoint initialization.")

    objective_dir = root_output_dir / objective
    checkpoints_dir = objective_dir / "checkpoints"
    objective_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(base_config.device)
    _set_seed(base_config.seed)

    product = _make_product(config=monthly_config, maturity=base_config.maturity, device=device)
    market_pricer = _make_market_pricer(base_config, device)
    black_scholes_pricer = _make_black_scholes_pricer(base_config, device)
    risk_measure = _make_risk_measure(base_config, device=device)
    control_grid = _make_control_grid(base_config, device)
    initial_cash = _initial_market_cash(
        base_config=base_config,
        monthly_config=monthly_config,
        market_pricer=market_pricer,
        device=device,
    )

    deep_feature_builder = _make_feature_builder(
        base_config,
        device=device,
        volatility_feature=base_config.deep_volatility_feature,
        include_time_to_maturity=(base_config.deep_policy_architecture != "time_indexed"),
        include_inventory=base_config.deep_include_inventory,
        include_implied_vol_feature=base_config.deep_include_implied_vol_feature,
    )
    residual_feature_builder = _make_feature_builder(
        base_config,
        device=device,
        volatility_feature=base_config.residual_volatility_feature,
        include_inventory=base_config.residual_include_inventory,
        include_implied_vol_feature=base_config.residual_include_implied_vol_feature,
    )

    evaluation_model = _make_model(base_config, device)
    master_grid = control_grid.merge(product.get_timegrid())
    evaluation_model.bind(master_grid)
    evaluation_generator = torch.Generator(device=device.type).manual_seed(base_config.seed + 10_000)
    evaluation_simulation = evaluation_model.simulate(
        batch_size=base_config.eval_batch_size,
        generator=evaluation_generator,
    )

    benchmark_results: dict[str, Any] = {}
    no_hedge_engine = HedgingEngine(
        product=_make_product(config=monthly_config, maturity=base_config.maturity, device=device),
        policy=ConstantHedgePolicy(0.0).to(device),
        initial_cash=initial_cash,
        transaction_cost_rate=base_config.transaction_cost_rate,
        max_abs_position=base_config.max_abs_position,
        state_enricher=None,
    )
    benchmark_results["no_hedge"] = evaluate_policy(
        policy_name="no_hedge",
        engine=no_hedge_engine,
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )

    bs_delta_engine = HedgingEngine(
        product=_make_product(config=monthly_config, maturity=base_config.maturity, device=device),
        policy=BSDeltaPolicy().to(device),
        initial_cash=initial_cash,
        transaction_cost_rate=base_config.transaction_cost_rate,
        max_abs_position=base_config.max_abs_position,
        state_enricher=_make_state_enricher(
            base_config=base_config,
            monthly_config=monthly_config,
            black_scholes_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            device=device,
            required_observables=("delta",),
        ),
    )
    benchmark_results["bs_delta"] = evaluate_policy(
        policy_name="bs_delta",
        engine=bs_delta_engine,
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )

    _set_seed(base_config.seed + 1)
    deep_policy = _make_deep_policy(
        base_config,
        feature_builder=deep_feature_builder,
        control_grid=control_grid,
        device=device,
    )
    deep_required_observables = deep_feature_builder.required_bs_observables()
    deep_engine = HedgingEngine(
        product=_make_product(config=monthly_config, maturity=base_config.maturity, device=device),
        policy=deep_policy,
        initial_cash=initial_cash,
        transaction_cost_rate=base_config.transaction_cost_rate,
        max_abs_position=base_config.max_abs_position,
        state_enricher=(
            None
            if not deep_required_observables
            else _make_state_enricher(
                base_config=base_config,
                monthly_config=monthly_config,
                black_scholes_pricer=black_scholes_pricer,
                market_pricer=market_pricer,
                device=device,
                required_observables=deep_required_observables,
            )
        ),
    )
    benchmark_results["deep"] = train_and_evaluate_policy(
        policy_name="deep",
        model=_make_model(base_config, device),
        engine=deep_engine,
        control_grid=control_grid,
        risk_measure=risk_measure,
        optimizer=torch.optim.Adam(deep_policy.parameters(), lr=base_config.learning_rate),
        evaluation_simulation=evaluation_simulation,
        training_kwargs=_training_kwargs(base_config),
    )
    _save_policy_checkpoint(
        path=checkpoints_dir / "deep.pt",
        policy_name="deep",
        policy=deep_policy,
        config=base_config,
        metrics=benchmark_results["deep"].metrics.to_dict(),
    )

    _set_seed(base_config.seed + 2)
    residual_policy = ResidualPolicy(
        benchmark_policy=BSDeltaPolicy().to(device),
        feature_builder=residual_feature_builder,
        hidden_sizes=base_config.hidden_sizes,
        zero_init_output=True,
    ).to(device)
    residual_engine = HedgingEngine(
        product=_make_product(config=monthly_config, maturity=base_config.maturity, device=device),
        policy=residual_policy,
        initial_cash=initial_cash,
        transaction_cost_rate=base_config.transaction_cost_rate,
        max_abs_position=base_config.max_abs_position,
        state_enricher=_make_state_enricher(
            base_config=base_config,
            monthly_config=monthly_config,
            black_scholes_pricer=black_scholes_pricer,
            market_pricer=market_pricer,
            device=device,
            required_observables=_merge_required_observables(("delta",), residual_feature_builder.required_bs_observables()),
        ),
    )
    benchmark_results["residual"] = train_and_evaluate_policy(
        policy_name="residual",
        model=_make_model(base_config, device),
        engine=residual_engine,
        control_grid=control_grid,
        risk_measure=risk_measure,
        optimizer=torch.optim.Adam(residual_policy.parameters(), lr=base_config.learning_rate),
        evaluation_simulation=evaluation_simulation,
        training_kwargs=_training_kwargs(base_config),
    )
    _save_policy_checkpoint(
        path=checkpoints_dir / "residual.pt",
        policy_name="residual",
        policy=residual_policy,
        config=base_config,
        metrics=benchmark_results["residual"].metrics.to_dict(),
    )

    _save_metrics_csv(path=objective_dir / "metrics.csv", benchmark_results=benchmark_results)
    _save_summary_json(
        path=objective_dir / "summary.json",
        base_config=base_config,
        monthly_config=monthly_config,
        benchmark_results=benchmark_results,
        initial_cash=initial_cash,
        objective=objective,
    )
    _save_training_curves_json(path=objective_dir / "training_curves.json", benchmark_results=benchmark_results)

    reevaluation_summary, pooled_results = _run_pooled_reevaluation(
        base_config=base_config,
        monthly_config=monthly_config,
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
        (objective_dir / f"reevaluation_pooled_{pooled_batch_size}_summary.json").write_text(
            json.dumps(reevaluation_summary, indent=2),
            encoding="utf-8",
        )

    diagnostic_enricher = _make_state_enricher(
        base_config=base_config,
        monthly_config=monthly_config,
        black_scholes_pricer=black_scholes_pricer,
        market_pricer=market_pricer,
        device=device,
        required_observables=("implied_vol", "delta", "gamma", "vega"),
    )
    explicit_summary = _correction_summary(
        frame=_collect_on_policy_correction_frame(
            base_config=base_config,
            monthly_config=monthly_config,
            device=device,
            control_grid=control_grid,
            feature_builder=residual_policy.feature_builder,
            policy=residual_policy,
            correction_fn=residual_policy.residual_response,
            state_enricher=diagnostic_enricher,
            diagnostic_num_batches=monthly_config.diagnostic_num_batches,
            diagnostic_batch_size=monthly_config.diagnostic_batch_size,
            diagnostic_seed_offset=monthly_config.diagnostic_seed_offset,
        ),
        output_dir=objective_dir,
        label="explicit",
    )
    implied_summary = _correction_summary(
        frame=_collect_on_policy_correction_frame(
            base_config=base_config,
            monthly_config=monthly_config,
            device=device,
            control_grid=control_grid,
            feature_builder=deep_policy.feature_builder,
            policy=deep_policy,
            correction_fn=lambda state: deep_policy(state) - state.bs_delta,
            state_enricher=diagnostic_enricher,
            diagnostic_num_batches=monthly_config.diagnostic_num_batches,
            diagnostic_batch_size=monthly_config.diagnostic_batch_size,
            diagnostic_seed_offset=monthly_config.diagnostic_seed_offset + 5000,
        ),
        output_dir=objective_dir,
        label="implied",
    )

    reevaluation_results = (
        reevaluation_summary["results"]
        if reevaluation_summary is not None
        else {name: result.metrics.to_dict() for name, result in benchmark_results.items()}
    )
    distribution_rows = []
    for policy_name in ("bs_delta", "deep", "residual"):
        metrics = reevaluation_results[policy_name]
        pnl = pooled_results[policy_name].pnl.detach().cpu() if pooled_results else None
        distribution_rows.append(
            {
                "policy_name": policy_name,
                "risk": float(metrics["risk"]),
                "mean_pnl": float(metrics["mean_pnl"]),
                "pnl_std": float(metrics["pnl_std"]),
                "turnover": float(metrics["turnover"]),
                "mean_transaction_cost": float(metrics["mean_transaction_cost"]),
                "pnl_q01": float(torch.quantile(pnl, 0.01).item()) if pnl is not None else float("nan"),
                "pnl_es01": _tail_mean(pnl, 0.01) if pnl is not None else float("nan"),
            }
        )
    distribution_frame = pd.DataFrame(distribution_rows)
    distribution_frame.to_csv(objective_dir / "reevaluation_distribution_summary.csv", index=False)

    return {
        "objective": objective,
        "product_type": "european_put_spread",
        "hedge_frequency": base_config.annual_hedge_frequency,
        "reference_strike": monthly_config.reference_strike,
        "lower_strike": monthly_config.lower_strike,
        "upper_strike": monthly_config.upper_strike,
        "bs_risk": float(distribution_frame.loc[distribution_frame["policy_name"] == "bs_delta", "risk"].iloc[0]),
        "deep_risk": float(distribution_frame.loc[distribution_frame["policy_name"] == "deep", "risk"].iloc[0]),
        "residual_risk": float(distribution_frame.loc[distribution_frame["policy_name"] == "residual", "risk"].iloc[0]),
        "residual_minus_deep_risk": float(
            distribution_frame.loc[distribution_frame["policy_name"] == "residual", "risk"].iloc[0]
            - distribution_frame.loc[distribution_frame["policy_name"] == "deep", "risk"].iloc[0]
        ),
        "deep_turnover": float(distribution_frame.loc[distribution_frame["policy_name"] == "deep", "turnover"].iloc[0]),
        "residual_turnover": float(distribution_frame.loc[distribution_frame["policy_name"] == "residual", "turnover"].iloc[0]),
        "deep_cost": float(distribution_frame.loc[distribution_frame["policy_name"] == "deep", "mean_transaction_cost"].iloc[0]),
        "residual_cost": float(distribution_frame.loc[distribution_frame["policy_name"] == "residual", "mean_transaction_cost"].iloc[0]),
        "explicit_mean_abs_correction": explicit_summary["mean_abs_correction"],
        "explicit_top_features": explicit_summary["top_features"],
        "explicit_full_r2": explicit_summary["full_linear_r2"],
        "implied_mean_abs_correction": implied_summary["mean_abs_correction"],
        "implied_top_features": implied_summary["top_features"],
        "implied_full_r2": implied_summary["full_linear_r2"],
    }


@hydra.main(version_base="1.3", config_path="../conf", config_name="put_spread_monthly_ablation")
def main(cfg: DictConfig) -> None:
    monthly_config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)

    summary_rows = [
        _evaluate_objective(
            objective=objective,
            cfg=cfg,
            monthly_config=monthly_config,
            root_output_dir=output_root / "runs",
        )
        for objective in monthly_config.objectives
    ]
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_root / "put_spread_monthly_summary.csv", index=False)

    print(f"Put-spread monthly ablation output dir: {output_root}")
    print()
    print(tabulate(summary_frame.to_dict(orient='records'), headers='keys', floatfmt='.6f'))


if __name__ == "__main__":
    main()
