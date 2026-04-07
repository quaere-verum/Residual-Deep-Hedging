from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
import torch
from tabulate import tabulate

try:
    from european_put_diagnostics import (
        _load_policy_suite,
        _load_source_summary,
        _save_resolved_config,
    )
    from european_put_mvp import (
        _make_control_grid,
        _make_model,
        _resolve_device,
    )
except ModuleNotFoundError:
    from experiments.european_put_diagnostics import (
        _load_policy_suite,
        _load_source_summary,
        _save_resolved_config,
    )
    from experiments.european_put_mvp import (
        _make_control_grid,
        _make_model,
        _resolve_device,
    )
from reshedge.policies.features import StateFeatureBuilder
from reshedge.products.european_put import EuropeanPut
from reshedge.simulation.simulation_state import SimulationState


@dataclass(frozen=True, slots=True)
class ResidualMappingConfig:
    source_run_dir: str
    device: str
    diagnostic_num_batches: int
    diagnostic_batch_size: int
    diagnostic_seed_offset: int
    feature_num_bins: int
    pair_heatmap_gridsize: int
    surface_spot_min_mult: float
    surface_spot_max_mult: float
    surface_spot_points: int
    surface_num_time_slices: int
    on_policy_inventory_num_bins: int
    inventory_response_min: float
    inventory_response_max: float
    inventory_response_points: int
    inventory_response_spots: tuple[float, ...]
    inventory_response_num_time_slices: int


def _config_from_hydra(cfg: DictConfig) -> ResidualMappingConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_spots = resolved.get("inventory_response_spots", [90.0, 100.0, 110.0])
    if not isinstance(raw_spots, list):
        raise ValueError("inventory_response_spots must be a list of spot values.")
    return ResidualMappingConfig(
        source_run_dir=str(resolved.get("source_run_dir", "")),
        device=str(resolved["device"]),
        diagnostic_num_batches=int(resolved["diagnostic_num_batches"]),
        diagnostic_batch_size=int(resolved["diagnostic_batch_size"]),
        diagnostic_seed_offset=int(resolved["diagnostic_seed_offset"]),
        feature_num_bins=int(resolved["feature_num_bins"]),
        pair_heatmap_gridsize=int(resolved["pair_heatmap_gridsize"]),
        surface_spot_min_mult=float(resolved["surface_spot_min_mult"]),
        surface_spot_max_mult=float(resolved["surface_spot_max_mult"]),
        surface_spot_points=int(resolved["surface_spot_points"]),
        surface_num_time_slices=int(resolved["surface_num_time_slices"]),
        on_policy_inventory_num_bins=int(resolved["on_policy_inventory_num_bins"]),
        inventory_response_min=float(resolved["inventory_response_min"]),
        inventory_response_max=float(resolved["inventory_response_max"]),
        inventory_response_points=int(resolved["inventory_response_points"]),
        inventory_response_spots=tuple(float(value) for value in raw_spots),
        inventory_response_num_time_slices=int(resolved["inventory_response_num_time_slices"]),
    )


def _resolve_source_run_dir(raw: str) -> Path:
    if raw:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"source_run_dir does not exist: {path}")
        return path

    candidates = sorted(
        Path("outputs").glob("*/*/*/summary.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError("No run summaries found under outputs/*/*/*/summary.json.")
    return candidates[-1].parent.resolve()


def _feature_names(feature_builder: StateFeatureBuilder) -> list[str]:
    names: list[str] = []
    if feature_builder.include_log_moneyness:
        names.append("log_moneyness")
    if feature_builder.include_time_to_maturity:
        names.append("time_to_maturity")
    if feature_builder.include_inventory:
        names.append("inventory")
    if feature_builder.include_barrier_alive:
        names.append("barrier_alive")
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


def _feature_group_specs(feature_names: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}

    local = [name for name in ("log_moneyness", "time_to_maturity") if name in feature_names]
    inventory = [name for name in ("inventory",) if name in feature_names]
    regime = [name for name in ("barrier_alive",) if name in feature_names]
    market = [
        name
        for name in (
            "sqrt_variance",
            "realized_vol",
            "implied_vol",
            "bs_price",
            "bs_delta",
            "bs_gamma",
            "bs_vega",
        )
        if name in feature_names
    ]

    if local:
        groups["local"] = local
    if inventory:
        groups["inventory"] = inventory
    if regime:
        groups["regime"] = regime
    if market:
        groups["market"] = market
    if local or inventory or regime:
        groups["state"] = local + inventory + regime
    if local or regime or market:
        groups["local+market"] = local + regime + market
    if inventory or regime or market:
        groups["inventory+market"] = inventory + regime + market
    groups["full"] = list(feature_names)
    return groups


def _feature_column_name(feature_name: str) -> str:
    return f"feature_{feature_name}"


def _feature_columns(feature_names: list[str]) -> list[str]:
    return [_feature_column_name(name) for name in feature_names]


def _decision_time_values(control_grid, maturity: float) -> list[float]:
    return [
        float(value.item())
        for value in control_grid.time_grid
        if not np.isclose(float(value.item()), maturity)
    ]


def _fit_linear_model(
    frame: pd.DataFrame,
    *,
    response: str,
    predictors: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    matrix = frame[predictors + [response]].dropna()
    x = matrix[predictors].to_numpy(dtype=float)
    y = matrix[response].to_numpy(dtype=float)
    if x.size == 0:
        raise ValueError("No valid rows remain after dropping NaNs.")

    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std < 1e-12] = 1.0
    x_scaled = (x - x_mean) / x_std

    y_mean = float(y.mean())
    y_std = float(y.std())
    if y_std < 1e-12:
        y_scaled = y - y_mean
    else:
        y_scaled = (y - y_mean) / y_std

    design = np.column_stack([np.ones(x_scaled.shape[0]), x_scaled])
    coefficients, _, _, _ = np.linalg.lstsq(design, y_scaled, rcond=None)
    fitted = design @ coefficients
    ss_res = float(np.sum((y_scaled - fitted) ** 2))
    ss_tot = float(np.sum((y_scaled - np.mean(y_scaled)) ** 2))
    r2 = 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot

    summary_row = {
        "response": response,
        "model_name": "+".join(predictors),
        "n_obs": int(x.shape[0]),
        "r2": r2,
    }
    coefficient_rows = [
        {
            "response": response,
            "model_name": "+".join(predictors),
            "predictor": predictor,
            "standardized_coefficient": float(coefficients[predictor_idx + 1]),
        }
        for predictor_idx, predictor in enumerate(predictors)
    ]
    return summary_row, coefficient_rows


def _univariate_explanatory_power(
    frame: pd.DataFrame,
    *,
    response: str,
    predictors: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for predictor in predictors:
        matrix = frame[[predictor, response]].dropna()
        x = matrix[predictor].to_numpy(dtype=float)
        y = matrix[response].to_numpy(dtype=float)
        if x.size == 0:
            continue
        design = np.column_stack([np.ones(x.shape[0]), x])
        coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        fitted = design @ coefficients
        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        correlation = (
            0.0
            if np.std(x) < 1e-12 or np.std(y) < 1e-12
            else float(np.corrcoef(x, y)[0, 1])
        )
        rows.append(
            {
                "response": response,
                "predictor": predictor,
                "r2": 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot,
                "correlation": correlation,
            }
        )
    return pd.DataFrame(rows)


def _multivariate_explanatory_power(
    frame: pd.DataFrame,
    *,
    response: str,
    model_specs: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    for family, predictors in model_specs.items():
        if not predictors:
            continue
        summary_row, coefficient_block = _fit_linear_model(
            frame,
            response=response,
            predictors=predictors,
        )
        summary_row["model_family"] = family
        summary_rows.append(summary_row)
        for row in coefficient_block:
            row["model_family"] = family
        coefficient_rows.extend(coefficient_block)
    return pd.DataFrame(summary_rows), pd.DataFrame(coefficient_rows)


def _feature_summary_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in columns:
        series = frame[column].dropna()
        rows.append(
            {
                "column": column,
                "count": int(series.shape[0]),
                "mean": float(series.mean()),
                "std": float(series.std(ddof=0)),
                "min": float(series.min()),
                "p01": float(series.quantile(0.01)),
                "p05": float(series.quantile(0.05)),
                "p50": float(series.quantile(0.50)),
                "p95": float(series.quantile(0.95)),
                "p99": float(series.quantile(0.99)),
                "max": float(series.max()),
            }
        )
    return pd.DataFrame(rows)


def _quantile_profile_table(
    frame: pd.DataFrame,
    *,
    feature_names: list[str],
    num_bins: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature_name in feature_names:
        matrix = frame[
            [feature_name, "residual_correction", "residual_delta", "bs_delta", "trade_to_target"]
        ].dropna()
        if matrix.empty:
            continue
        quantile_bins = pd.qcut(
            matrix[feature_name],
            q=min(num_bins, matrix[feature_name].nunique()),
            duplicates="drop",
        )
        grouped = matrix.groupby(quantile_bins, observed=True)
        for bin_idx, (_, group) in enumerate(grouped):
            rows.append(
                {
                    "feature": feature_name,
                    "bin_index": bin_idx,
                    "feature_min": float(group[feature_name].min()),
                    "feature_mean": float(group[feature_name].mean()),
                    "feature_max": float(group[feature_name].max()),
                    "count": int(group.shape[0]),
                    "mean_correction": float(group["residual_correction"].mean()),
                    "mean_abs_correction": float(group["residual_correction"].abs().mean()),
                    "mean_residual_delta": float(group["residual_delta"].mean()),
                    "mean_bs_delta": float(group["bs_delta"].mean()),
                    "mean_trade_to_target": float(group["trade_to_target"].mean()),
                    "mean_abs_trade_to_target": float(group["trade_to_target"].abs().mean()),
                }
            )
    return pd.DataFrame(rows)


def _collect_on_policy_feature_frame(
    *,
    run_config,
    analysis_config: ResidualMappingConfig,
    control_grid,
    residual_policy,
    state_enricher,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, float]]:
    product = EuropeanPut(maturity=run_config.maturity, strike=run_config.strike).to(device)
    master_grid = control_grid.merge(product.get_timegrid())
    maturity = run_config.maturity
    is_maturity = torch.isclose(
        control_grid.time_grid,
        torch.tensor(
            maturity,
            dtype=control_grid.time_grid.dtype,
            device=control_grid.time_grid.device,
        ),
    )
    decision_times = control_grid.time_grid[~is_maturity]
    decision_indices = master_grid.find_times_in_grid(decision_times)
    feature_builder = residual_policy.feature_builder
    feature_names = _feature_names(feature_builder)
    feature_columns = _feature_columns(feature_names)

    rows: list[pd.DataFrame] = []
    max_abs_consistency_gap = 0.0
    mean_abs_consistency_gap_numerator = 0.0
    consistency_count = 0

    for batch_idx in range(analysis_config.diagnostic_num_batches):
        seed = run_config.seed + analysis_config.diagnostic_seed_offset + batch_idx
        model = _make_model(run_config, device)
        model.bind(master_grid)
        generator = torch.Generator(device=device.type).manual_seed(seed)
        simulation = model.simulate(
            batch_size=analysis_config.diagnostic_batch_size,
            generator=generator,
        )
        if simulation.variance is None:
            raise RuntimeError("simulation.variance is required for residual mapping analysis.")

        batch_size = simulation.spot.shape[0]
        current_inventory = torch.zeros((batch_size,), device=device, dtype=simulation.spot.dtype)
        with torch.no_grad():
            for decision_idx, time_value in enumerate(decision_times):
                grid_index = int(decision_indices[decision_idx].item())
                t = float(time_value.item())
                t_prev = (
                    float(decision_times[decision_idx - 1].item())
                    if decision_idx > 0
                    else t
                )
                t_next = (
                    float(decision_times[decision_idx + 1].item())
                    if decision_idx + 1 < decision_times.numel()
                    else maturity
                )

                previous_grid_index = (
                    int(decision_indices[decision_idx - 1].item())
                    if decision_idx > 0
                    else grid_index
                )
                spot_t = simulation.spot[:, grid_index]
                previous_spot = simulation.spot[:, previous_grid_index]
                log_return = torch.zeros_like(spot_t)
                if decision_idx > 0:
                    log_return = torch.log(spot_t / previous_spot)

                state = SimulationState(
                    spot=spot_t,
                    spot_previous=previous_spot,
                    variance=simulation.variance[:, grid_index],
                    short_rate=(
                        simulation.short_rate[:, grid_index]
                        if simulation.short_rate is not None
                        else None
                    ),
                    quoted_surface=(
                        simulation.quoted_surface.at_time(grid_index)
                        if simulation.quoted_surface is not None
                        else None
                    ),
                    inventory=current_inventory,
                    log_return=log_return,
                    t_prev=t_prev,
                    t=t,
                    t_next=t_next,
                )
                maybe_state = state_enricher(state)
                if maybe_state is not None:
                    state = maybe_state

                features = feature_builder.build(state)
                residual_correction = residual_policy.residual_response(state)
                residual_delta = residual_policy(state)
                if state.bs_delta is None:
                    raise RuntimeError("Residual mapping analysis requires bs_delta in enriched state.")
                bs_delta = state.bs_delta
                consistency_gap = residual_delta - bs_delta - residual_correction
                max_abs_consistency_gap = max(
                    max_abs_consistency_gap,
                    float(consistency_gap.abs().max().item()),
                )
                mean_abs_consistency_gap_numerator += float(consistency_gap.abs().sum().item())
                consistency_count += int(consistency_gap.numel())

                trade_to_target = residual_delta - current_inventory

                frame = pd.DataFrame(
                    {
                        "batch_idx": np.full(batch_size, batch_idx, dtype=int),
                        "t": np.full(batch_size, t, dtype=float),
                        "time_to_maturity": np.full(batch_size, maturity - t, dtype=float),
                        "spot": spot_t.detach().cpu().numpy(),
                        "spot_previous": previous_spot.detach().cpu().numpy(),
                        "log_moneyness": torch.log(spot_t / run_config.strike).detach().cpu().numpy(),
                        "variance": state.variance.detach().cpu().numpy()
                        if state.variance is not None
                        else np.full(batch_size, np.nan, dtype=float),
                        "log_return": log_return.detach().cpu().numpy(),
                        "inventory": current_inventory.detach().cpu().numpy(),
                        "implied_vol": state.bs_implied_vol.detach().cpu().numpy()
                        if state.bs_implied_vol is not None
                        else np.full(batch_size, np.nan, dtype=float),
                        "bs_price": state.bs_price.detach().cpu().numpy()
                        if state.bs_price is not None
                        else np.full(batch_size, np.nan, dtype=float),
                        "bs_delta": bs_delta.detach().cpu().numpy(),
                        "bs_gamma": state.bs_gamma.detach().cpu().numpy()
                        if state.bs_gamma is not None
                        else np.full(batch_size, np.nan, dtype=float),
                        "bs_vega": state.bs_vega.detach().cpu().numpy()
                        if state.bs_vega is not None
                        else np.full(batch_size, np.nan, dtype=float),
                        "residual_correction": residual_correction.detach().cpu().numpy(),
                        "residual_delta": residual_delta.detach().cpu().numpy(),
                        "trade_to_target": trade_to_target.detach().cpu().numpy(),
                        "consistency_gap": consistency_gap.detach().cpu().numpy(),
                    }
                )
                feature_array = features.detach().cpu().numpy()
                for feature_idx, feature_column in enumerate(feature_columns):
                    frame[feature_column] = feature_array[:, feature_idx]
                rows.append(frame)

                current_inventory = residual_delta.detach()

    feature_frame = pd.concat(rows, ignore_index=True)
    summary = {
        "max_abs_consistency_gap": max_abs_consistency_gap,
        "mean_abs_consistency_gap": (
            0.0 if consistency_count == 0 else mean_abs_consistency_gap_numerator / consistency_count
        ),
        "num_rows": int(feature_frame.shape[0]),
    }
    return feature_frame, summary


def _build_representative_inventory_profile(
    *,
    feature_frame: pd.DataFrame,
    control_grid,
    maturity: float,
    num_bins: int,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for time_value in _decision_time_values(control_grid, maturity):
        subset = feature_frame[np.isclose(feature_frame["t"], time_value)][
            ["spot", "inventory", "time_to_maturity"]
        ].dropna()
        if subset.empty:
            continue
        unique_spots = int(subset["spot"].nunique())
        effective_bins = max(1, min(num_bins, unique_spots))
        if effective_bins == 1:
            grouped = pd.DataFrame(
                [
                    {
                        "spot_center": float(subset["spot"].median()),
                        "representative_inventory": float(subset["inventory"].median()),
                        "mean_inventory": float(subset["inventory"].mean()),
                        "time_to_maturity": float(subset["time_to_maturity"].median()),
                        "n": int(subset.shape[0]),
                    }
                ]
            )
        else:
            working = subset.assign(
                spot_bin=pd.qcut(
                    subset["spot"],
                    q=effective_bins,
                    duplicates="drop",
                )
            )
            grouped = (
                working.groupby("spot_bin", observed=True, as_index=False)
                .agg(
                    spot_center=("spot", "median"),
                    representative_inventory=("inventory", "median"),
                    mean_inventory=("inventory", "mean"),
                    time_to_maturity=("time_to_maturity", "median"),
                    n=("inventory", "size"),
                )
                .drop(columns="spot_bin")
            )
        grouped["t"] = time_value
        rows.append(grouped)
    if not rows:
        return pd.DataFrame(
            columns=[
                "t",
                "time_to_maturity",
                "spot_center",
                "representative_inventory",
                "mean_inventory",
                "n",
            ]
        )
    profile = pd.concat(rows, ignore_index=True)
    return profile[
        [
            "t",
            "time_to_maturity",
            "spot_center",
            "representative_inventory",
            "mean_inventory",
            "n",
        ]
    ]


def _interpolate_inventory_reference(
    *,
    inventory_profile: pd.DataFrame,
    time_value: float,
    spot_grid: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    subset = inventory_profile[np.isclose(inventory_profile["t"], time_value)].copy()
    if subset.empty:
        return torch.zeros_like(spot_grid)
    subset = subset.sort_values("spot_center").drop_duplicates(subset="spot_center", keep="last")
    spot_centers = subset["spot_center"].to_numpy(dtype=float)
    inventories = subset["representative_inventory"].to_numpy(dtype=float)
    query_spots = spot_grid.detach().cpu().numpy()
    if spot_centers.size == 1:
        interpolated = np.full(query_spots.shape, inventories[0], dtype=float)
    else:
        interpolated = np.interp(
            query_spots,
            spot_centers,
            inventories,
            left=inventories[0],
            right=inventories[-1],
        )
    return torch.as_tensor(interpolated, device=device, dtype=spot_grid.dtype)


def _build_inventory_surface(
    *,
    run_config,
    analysis_config: ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    inventory_profile: pd.DataFrame | None,
    residual_policy,
    state_enricher,
    device: torch.device,
    inventory_source: str,
) -> pd.DataFrame:
    spot_grid = torch.linspace(
        analysis_config.surface_spot_min_mult * run_config.strike,
        analysis_config.surface_spot_max_mult * run_config.strike,
        analysis_config.surface_spot_points,
        device=device,
        dtype=torch.float32,
    )
    feature_builder = residual_policy.feature_builder
    feature_names = _feature_names(feature_builder)
    feature_columns = _feature_columns(feature_names)
    control_times = control_grid.time_grid

    frames: list[pd.DataFrame] = []
    with torch.no_grad():
        for time_idx, time_value in enumerate(control_times):
            t = float(time_value.item())
            if np.isclose(t, run_config.maturity):
                continue
            t_prev = float(control_times[time_idx - 1].item()) if time_idx > 0 else t
            t_next = (
                float(control_times[time_idx + 1].item())
                if time_idx + 1 < control_times.numel()
                else run_config.maturity
            )
            variance_value = float(representative_variances.loc[t])
            variance = torch.full_like(spot_grid, variance_value)
            inventory_values = (
                torch.zeros_like(spot_grid)
                if inventory_profile is None
                else _interpolate_inventory_reference(
                    inventory_profile=inventory_profile,
                    time_value=t,
                    spot_grid=spot_grid,
                    device=device,
                )
            )
            state = SimulationState(
                spot=spot_grid,
                spot_previous=spot_grid,
                variance=variance,
                inventory=inventory_values,
                log_return=torch.zeros_like(spot_grid),
                t_prev=t_prev,
                t=t,
                t_next=t_next,
            )
            maybe_state = state_enricher(state)
            if maybe_state is not None:
                state = maybe_state

            features = feature_builder.build(state)
            residual_correction = residual_policy.residual_response(state)
            residual_delta = residual_policy(state)
            if state.bs_delta is None:
                raise RuntimeError("Residual mapping analysis requires bs_delta in enriched state.")
            frame = pd.DataFrame(
                {
                    "t": np.full(spot_grid.numel(), t, dtype=float),
                    "time_to_maturity": np.full(
                        spot_grid.numel(),
                        run_config.maturity - t,
                        dtype=float,
                    ),
                    "spot": spot_grid.detach().cpu().numpy(),
                    "log_moneyness": torch.log(spot_grid / run_config.strike).detach().cpu().numpy(),
                    "inventory": inventory_values.detach().cpu().numpy(),
                    "variance": variance.detach().cpu().numpy(),
                    "implied_vol": state.bs_implied_vol.detach().cpu().numpy()
                    if state.bs_implied_vol is not None
                    else np.full(spot_grid.numel(), np.nan, dtype=float),
                    "residual_correction": residual_correction.detach().cpu().numpy(),
                    "residual_delta": residual_delta.detach().cpu().numpy(),
                    "bs_delta": state.bs_delta.detach().cpu().numpy(),
                    "inventory_source": np.full(spot_grid.numel(), inventory_source),
                }
            )
            feature_array = features.detach().cpu().numpy()
            for feature_idx, feature_column in enumerate(feature_columns):
                frame[feature_column] = feature_array[:, feature_idx]
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _build_zero_inventory_surface(
    *,
    run_config,
    analysis_config: ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    residual_policy,
    state_enricher,
    device: torch.device,
) -> pd.DataFrame:
    return _build_inventory_surface(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        inventory_profile=None,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        inventory_source="zero_inventory",
    )


def _build_on_policy_inventory_surface(
    *,
    run_config,
    analysis_config: ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    inventory_profile: pd.DataFrame,
    residual_policy,
    state_enricher,
    device: torch.device,
) -> pd.DataFrame:
    return _build_inventory_surface(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        inventory_profile=inventory_profile,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        inventory_source="median_on_policy_inventory",
    )


def _select_time_slice_values(control_grid, num_slices: int, maturity: float) -> list[float]:
    decision_times = _decision_time_values(control_grid, maturity)
    indices = sorted(
        set(np.linspace(0, len(decision_times) - 1, num=max(num_slices, 1), dtype=int))
    )
    return [decision_times[idx] for idx in indices]


def _plot_feature_profiles(
    *,
    profile_table: pd.DataFrame,
    feature_names: list[str],
    output_path: Path,
) -> None:
    ncols = 2
    nrows = int(np.ceil(len(feature_names) / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12, 3.5 * nrows),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes).reshape(-1)

    for axis, feature_name in zip(axes_array, feature_names):
        subset = profile_table[profile_table["feature"] == feature_name].sort_values("feature_mean")
        axis.plot(
            subset["feature_mean"],
            subset["mean_correction"],
            marker="o",
            linewidth=2.0,
        )
        axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        axis.set_title(feature_name)
        axis.set_xlabel(feature_name)
        axis.set_ylabel("Mean residual correction")
        axis.grid(alpha=0.25)

    for axis in axes_array[len(feature_names):]:
        axis.axis("off")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_pair_heatmaps(
    *,
    frame: pd.DataFrame,
    candidate_pairs: list[tuple[str, str]],
    gridsize: int,
    output_path: Path,
) -> None:
    pairs = [pair for pair in candidate_pairs if pair[0] in frame.columns and pair[1] in frame.columns]
    if not pairs:
        return

    pairs = pairs[:4]
    vmax = float(np.quantile(np.abs(frame["residual_correction"].to_numpy()), 0.99))
    ncols = 2
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12, 4.5 * nrows),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes).reshape(-1)
    for axis, (x_name, y_name) in zip(axes_array, pairs):
        image = axis.hexbin(
            frame[x_name].to_numpy(dtype=float),
            frame[y_name].to_numpy(dtype=float),
            C=frame["residual_correction"].to_numpy(dtype=float),
            reduce_C_function=np.mean,
            gridsize=gridsize,
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            mincnt=10,
        )
        axis.set_title(f"{x_name} vs {y_name}")
        axis.set_xlabel(x_name)
        axis.set_ylabel(y_name)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Mean correction")
    for axis in axes_array[len(pairs):]:
        axis.axis("off")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_zero_inventory_correction_heatmap(
    *,
    surface_frame: pd.DataFrame,
    output_path: Path,
    title: str = "Residual correction at inventory = 0",
) -> None:
    grid = surface_frame.pivot(
        index="time_to_maturity",
        columns="log_moneyness",
        values="residual_correction",
    ).sort_index()
    vmax = float(np.abs(grid.to_numpy()).max())
    fig, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    image = axis.imshow(
        grid.to_numpy(),
        aspect="auto",
        origin="lower",
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
    )
    axis.set_title(title)
    axis.set_xlabel("Log-moneyness")
    axis.set_ylabel("Time to maturity")
    x_positions = np.linspace(0, grid.shape[1] - 1, num=min(6, grid.shape[1]), dtype=int)
    y_positions = np.linspace(0, grid.shape[0] - 1, num=min(6, grid.shape[0]), dtype=int)
    axis.set_xticks(x_positions)
    axis.set_xticklabels([f"{grid.columns[idx]:.2f}" for idx in x_positions])
    axis.set_yticks(y_positions)
    axis.set_yticklabels([f"{grid.index[idx]:.2f}" for idx in y_positions])
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Correction")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_zero_inventory_delta_slices(
    *,
    surface_frame: pd.DataFrame,
    slice_times: list[float],
    output_path: Path,
    residual_label: str = "Residual target",
    correction_label: str = "Correction",
) -> None:
    ncols = 2
    nrows = int(np.ceil(len(slice_times) / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12, 4 * nrows),
        sharex=True,
        sharey=True,
    )
    axes_array = np.atleast_1d(axes).reshape(-1)
    for axis, time_value in zip(axes_array, slice_times):
        subset = surface_frame[np.isclose(surface_frame["t"], time_value)].sort_values("spot")
        tau = float(subset["time_to_maturity"].iloc[0])
        axis.plot(subset["spot"], subset["bs_delta"], label="BS delta", linewidth=2.0)
        axis.plot(
            subset["spot"],
            subset["residual_delta"],
            label=residual_label,
            linewidth=2.0,
        )
        axis.plot(
            subset["spot"],
            subset["residual_correction"],
            label=correction_label,
            linewidth=1.75,
            linestyle="--",
        )
        axis.set_title(f"t={time_value:.2f}, tau={tau:.2f}")
        axis.set_xlabel("Spot")
        axis.set_ylabel("Target / correction")
        axis.grid(alpha=0.25)
    for axis in axes_array[len(slice_times):]:
        axis.axis("off")
    handles, labels = axes_array[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_inventory_correction_slices(
    *,
    run_config,
    analysis_config: ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    residual_policy,
    state_enricher,
    device: torch.device,
    output_path: Path,
) -> pd.DataFrame:
    if not residual_policy.feature_builder.include_inventory:
        return pd.DataFrame()

    inventory_grid = torch.linspace(
        analysis_config.inventory_response_min,
        analysis_config.inventory_response_max,
        analysis_config.inventory_response_points,
        device=device,
        dtype=torch.float32,
    )
    slice_times = _select_time_slice_values(
        control_grid,
        analysis_config.inventory_response_num_time_slices,
        run_config.maturity,
    )
    rows: list[dict[str, float]] = []
    fig, axes = plt.subplots(
        nrows=len(slice_times),
        ncols=len(analysis_config.inventory_response_spots),
        figsize=(4.5 * len(analysis_config.inventory_response_spots), 3.8 * len(slice_times)),
        sharex=True,
        sharey=True,
    )
    axes_array = np.atleast_2d(axes)

    with torch.no_grad():
        for row_idx, t in enumerate(slice_times):
            time_index = int(np.argmin(np.abs(control_grid.time_grid.detach().cpu().numpy() - t)))
            t_prev = float(control_grid.time_grid[time_index - 1].item()) if time_index > 0 else t
            t_next = (
                float(control_grid.time_grid[time_index + 1].item())
                if time_index + 1 < control_grid.time_grid.numel()
                else run_config.maturity
            )
            variance_value = float(representative_variances.loc[t])
            variance = torch.full_like(inventory_grid, variance_value)
            tau = run_config.maturity - t

            for col_idx, spot_value in enumerate(analysis_config.inventory_response_spots):
                spot = torch.full_like(inventory_grid, float(spot_value))
                state = SimulationState(
                    spot=spot,
                    spot_previous=spot,
                    variance=variance,
                    inventory=inventory_grid,
                    log_return=torch.zeros_like(inventory_grid),
                    t_prev=t_prev,
                    t=t,
                    t_next=t_next,
                )
                maybe_state = state_enricher(state)
                if maybe_state is not None:
                    state = maybe_state

                correction = residual_policy.residual_response(state)
                axis = axes_array[row_idx, col_idx]
                axis.plot(
                    inventory_grid.detach().cpu().numpy(),
                    correction.detach().cpu().numpy(),
                    linewidth=2.0,
                )
                axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
                axis.set_title(f"S={spot_value:.0f}, tau={tau:.3f}")
                axis.grid(alpha=0.25)
                if row_idx == len(slice_times) - 1:
                    axis.set_xlabel("Current inventory")
                if col_idx == 0:
                    axis.set_ylabel("Residual correction")

                for inventory_value, correction_value in zip(
                    inventory_grid.detach().cpu().numpy(),
                    correction.detach().cpu().numpy(),
                ):
                    rows.append(
                        {
                            "t": float(t),
                            "time_to_maturity": float(tau),
                            "spot": float(spot_value),
                            "inventory": float(inventory_value),
                            "residual_correction": float(correction_value),
                        }
                    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def _write_summary_json(
    *,
    output_path: Path,
    source_run_dir: Path,
    feature_names: list[str],
    feature_columns: list[str],
    feature_groups: dict[str, list[str]],
    consistency_summary: dict[str, float],
    top_univariate_rows: list[dict[str, Any]],
) -> None:
    payload = {
        "source_run_dir": str(source_run_dir),
        "feature_names": feature_names,
        "feature_columns": [
            {"feature": feature_name, "column": feature_column}
            for feature_name, feature_column in zip(feature_names, feature_columns, strict=True)
        ],
        "feature_groups": feature_groups,
        "consistency_summary": consistency_summary,
        "top_univariate_explanatory_power": top_univariate_rows,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(version_base="1.3", config_path="../conf", config_name="residual_mapping_analysis")
def main(cfg: DictConfig) -> None:
    analysis_config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    source_run_dir = _resolve_source_run_dir(analysis_config.source_run_dir)
    run_config, initial_cash, _ = _load_source_summary(source_run_dir)
    device_name = analysis_config.device if analysis_config.device != "source" else run_config.device
    device = _resolve_device(device_name)
    control_grid = _make_control_grid(run_config, device)

    _, state_enricher, _, residual_policy = _load_policy_suite(
        source_run_dir=source_run_dir,
        run_config=run_config,
        initial_cash=initial_cash,
        device=device,
    )
    residual_policy.eval()
    feature_names = _feature_names(residual_policy.feature_builder)
    feature_columns = _feature_columns(feature_names)
    feature_groups = _feature_group_specs(feature_names)
    feature_group_columns = {
        group_name: [_feature_column_name(feature_name) for feature_name in group_features]
        for group_name, group_features in feature_groups.items()
    }

    feature_frame, consistency_summary = _collect_on_policy_feature_frame(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
    )
    feature_frame.to_csv(output_dir / "on_policy_feature_frame.csv", index=False)

    summary_columns = list(feature_columns) + [
        "residual_correction",
        "residual_delta",
        "trade_to_target",
    ]
    feature_summary = _feature_summary_table(feature_frame, summary_columns)
    feature_summary.to_csv(output_dir / "feature_summary.csv", index=False)

    univariate_summary = _univariate_explanatory_power(
        feature_frame,
        response="residual_correction",
        predictors=feature_columns,
    ).sort_values("r2", ascending=False)
    univariate_summary["feature"] = univariate_summary["predictor"].str.removeprefix("feature_")
    univariate_summary["predictor"] = univariate_summary["feature"]
    univariate_summary.to_csv(output_dir / "univariate_explanatory_power.csv", index=False)

    multivariate_summary, coefficient_summary = _multivariate_explanatory_power(
        feature_frame,
        response="residual_correction",
        model_specs=feature_group_columns,
    )
    multivariate_summary["model_name"] = multivariate_summary["model_name"].str.replace(
        "feature_",
        "",
        regex=False,
    )
    coefficient_summary["model_name"] = coefficient_summary["model_name"].str.replace(
        "feature_",
        "",
        regex=False,
    )
    coefficient_summary["predictor"] = coefficient_summary["predictor"].str.replace(
        "feature_",
        "",
        regex=False,
    )
    coefficient_summary["feature"] = coefficient_summary["predictor"].str.removeprefix("feature_")
    multivariate_summary.sort_values("r2", ascending=False).to_csv(
        output_dir / "multivariate_explanatory_power.csv",
        index=False,
    )
    coefficient_summary.to_csv(output_dir / "multivariate_coefficients.csv", index=False)

    profile_table = _quantile_profile_table(
        feature_frame,
        feature_names=feature_columns,
        num_bins=analysis_config.feature_num_bins,
    )
    profile_table["feature"] = profile_table["feature"].str.removeprefix("feature_")
    profile_table.to_csv(output_dir / "feature_quantile_profiles.csv", index=False)

    _plot_feature_profiles(
        profile_table=profile_table,
        feature_names=feature_names,
        output_path=output_dir / "feature_response_profiles.png",
    )
    _plot_feature_pair_heatmaps(
        frame=feature_frame,
        candidate_pairs=[
            ("bs_delta", "implied_vol"),
            ("log_moneyness", "time_to_maturity"),
            ("inventory", "bs_delta"),
            ("bs_vega", "time_to_maturity"),
        ],
        gridsize=analysis_config.pair_heatmap_gridsize,
        output_path=output_dir / "feature_pair_heatmaps.png",
    )

    representative_variances = (
        feature_frame.groupby("t", as_index=True)["variance"].median().sort_index()
    )
    on_policy_inventory_profile = _build_representative_inventory_profile(
        feature_frame=feature_frame,
        control_grid=control_grid,
        maturity=run_config.maturity,
        num_bins=analysis_config.on_policy_inventory_num_bins,
    )
    if not on_policy_inventory_profile.empty:
        on_policy_inventory_profile.to_csv(
            output_dir / "on_policy_inventory_profile.csv",
            index=False,
        )
    zero_inventory_surface = _build_zero_inventory_surface(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
    )
    zero_inventory_surface.to_csv(output_dir / "zero_inventory_surface.csv", index=False)
    _plot_zero_inventory_correction_heatmap(
        surface_frame=zero_inventory_surface,
        output_path=output_dir / "zero_inventory_correction_heatmap.png",
    )
    slice_times = _select_time_slice_values(
        control_grid,
        analysis_config.surface_num_time_slices,
        run_config.maturity,
    )
    _plot_zero_inventory_delta_slices(
        surface_frame=zero_inventory_surface,
        slice_times=slice_times,
        output_path=output_dir / "zero_inventory_delta_slices.png",
    )
    if not on_policy_inventory_profile.empty:
        on_policy_inventory_surface = _build_on_policy_inventory_surface(
            run_config=run_config,
            analysis_config=analysis_config,
            control_grid=control_grid,
            representative_variances=representative_variances,
            inventory_profile=on_policy_inventory_profile,
            residual_policy=residual_policy,
            state_enricher=state_enricher,
            device=device,
        )
        on_policy_inventory_surface.to_csv(
            output_dir / "on_policy_inventory_surface.csv",
            index=False,
        )
        _plot_zero_inventory_correction_heatmap(
            surface_frame=on_policy_inventory_surface,
            output_path=output_dir / "on_policy_inventory_correction_heatmap.png",
            title="Residual correction at representative on-policy inventory",
        )
        _plot_zero_inventory_delta_slices(
            surface_frame=on_policy_inventory_surface,
            slice_times=slice_times,
            output_path=output_dir / "on_policy_inventory_delta_slices.png",
            residual_label="Residual target (on-policy inventory)",
            correction_label="Correction (on-policy inventory)",
        )

    inventory_response = _plot_inventory_correction_slices(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        output_path=output_dir / "inventory_correction_slices.png",
    )
    if not inventory_response.empty:
        inventory_response.to_csv(output_dir / "inventory_correction_slices.csv", index=False)

    _write_summary_json(
        output_path=output_dir / "analysis_summary.json",
        source_run_dir=source_run_dir,
        feature_names=feature_names,
        feature_columns=feature_columns,
        feature_groups=feature_groups,
        consistency_summary=consistency_summary,
        top_univariate_rows=univariate_summary[["feature", "r2", "correlation"]]
        .head(5)
        .to_dict(orient="records"),
    )

    print(f"Source run dir: {source_run_dir}")
    print(f"Residual mapping output dir: {output_dir}")
    print()
    print("Configured residual features:")
    print(", ".join(feature_names))
    print()
    print("Consistency check:")
    print(
        tabulate(
            [consistency_summary],
            headers="keys",
            floatfmt=".8f",
        )
    )
    print()
    print("Top univariate explanatory power:")
    print(
        tabulate(
            univariate_summary[["feature", "r2", "correlation"]]
            .head(min(8, len(univariate_summary)))
            .to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )
    print()
    print("Multivariate explanatory power:")
    print(
        tabulate(
            multivariate_summary.sort_values("r2", ascending=False).to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
