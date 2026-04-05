from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig
import pandas as pd
import torch
from tabulate import tabulate

import residual_mapping_analysis as residual_analysis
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
from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.policies.residual_policy import ImpliedResidualPolicy
from reshedge.products.european_put import EuropeanPut
from reshedge.simulation.simulation_state import SimulationState


RESPONSE_COLUMN = "implied_residual"
TARGET_COLUMN = "deep_delta"
CORRECTION_ALIAS_COLUMN = "deep_correction"
ANALYSIS_KIND = "implied_deep_residual"
CONSISTENCY_RELATION = "bs_delta - deep_delta - implied_residual"


def _compat_response_frame(frame: pd.DataFrame) -> pd.DataFrame:
    compat = frame.copy()
    compat["residual_correction"] = compat[RESPONSE_COLUMN]
    compat["residual_delta"] = compat[TARGET_COLUMN]
    return compat


def _collect_on_policy_feature_frame(
    *,
    run_config,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    deep_policy,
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
    feature_builder = deep_policy.feature_builder
    feature_names = residual_analysis._feature_names(feature_builder)
    feature_columns = residual_analysis._feature_columns(feature_names)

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
            raise RuntimeError("simulation.variance is required for implied residual analysis.")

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
                deep_delta = deep_policy(state)
                if state.bs_delta is None:
                    raise RuntimeError("Implied residual analysis requires bs_delta in enriched state.")
                bs_delta = state.bs_delta
                implied_residual = deep_policy.residual_response(state)
                deep_correction = deep_delta - bs_delta
                consistency_gap = bs_delta - deep_delta - implied_residual
                max_abs_consistency_gap = max(
                    max_abs_consistency_gap,
                    float(consistency_gap.abs().max().item()),
                )
                mean_abs_consistency_gap_numerator += float(consistency_gap.abs().sum().item())
                consistency_count += int(consistency_gap.numel())

                trade_to_target = deep_delta - current_inventory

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
                        RESPONSE_COLUMN: implied_residual.detach().cpu().numpy(),
                        TARGET_COLUMN: deep_delta.detach().cpu().numpy(),
                        CORRECTION_ALIAS_COLUMN: deep_correction.detach().cpu().numpy(),
                        "trade_to_target": trade_to_target.detach().cpu().numpy(),
                        "consistency_gap": consistency_gap.detach().cpu().numpy(),
                    }
                )
                feature_array = features.detach().cpu().numpy()
                for feature_idx, feature_column in enumerate(feature_columns):
                    frame[feature_column] = feature_array[:, feature_idx]
                rows.append(frame)

                current_inventory = deep_delta.detach()

    feature_frame = pd.concat(rows, ignore_index=True)
    summary = {
        "max_abs_consistency_gap": max_abs_consistency_gap,
        "mean_abs_consistency_gap": (
            0.0 if consistency_count == 0 else mean_abs_consistency_gap_numerator / consistency_count
        ),
        "num_rows": int(feature_frame.shape[0]),
    }
    return feature_frame, summary


def _build_inventory_surface(
    *,
    run_config,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    inventory_profile: pd.DataFrame | None,
    deep_policy,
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
    feature_builder = deep_policy.feature_builder
    feature_names = residual_analysis._feature_names(feature_builder)
    feature_columns = residual_analysis._feature_columns(feature_names)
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
                else residual_analysis._interpolate_inventory_reference(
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
            deep_delta = deep_policy(state)
            if state.bs_delta is None:
                raise RuntimeError("Implied residual analysis requires bs_delta in enriched state.")
            implied_residual = deep_policy.residual_response(state)
            deep_correction = deep_delta - state.bs_delta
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
                    RESPONSE_COLUMN: implied_residual.detach().cpu().numpy(),
                    TARGET_COLUMN: deep_delta.detach().cpu().numpy(),
                    CORRECTION_ALIAS_COLUMN: deep_correction.detach().cpu().numpy(),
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
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    deep_policy,
    state_enricher,
    device: torch.device,
) -> pd.DataFrame:
    return _build_inventory_surface(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        inventory_profile=None,
        deep_policy=deep_policy,
        state_enricher=state_enricher,
        device=device,
        inventory_source="zero_inventory",
    )


def _build_on_policy_inventory_surface(
    *,
    run_config,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    inventory_profile: pd.DataFrame,
    deep_policy,
    state_enricher,
    device: torch.device,
) -> pd.DataFrame:
    return _build_inventory_surface(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        inventory_profile=inventory_profile,
        deep_policy=deep_policy,
        state_enricher=state_enricher,
        device=device,
        inventory_source="median_on_policy_inventory",
    )


def _plot_inventory_implied_residual_slices(
    *,
    run_config,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    deep_policy,
    state_enricher,
    device: torch.device,
    output_path: Path,
) -> pd.DataFrame:
    if not deep_policy.feature_builder.include_inventory:
        return pd.DataFrame()

    inventory_grid = torch.linspace(
        analysis_config.inventory_response_min,
        analysis_config.inventory_response_max,
        analysis_config.inventory_response_points,
        device=device,
        dtype=torch.float32,
    )
    slice_times = residual_analysis._select_time_slice_values(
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
                if state.bs_delta is None:
                    raise RuntimeError("Implied residual analysis requires bs_delta in enriched state.")

                deep_delta = deep_policy(state)
                implied_residual = deep_policy.residual_response(state)
                deep_correction = deep_delta - state.bs_delta
                axis = axes_array[row_idx, col_idx]
                axis.plot(
                    inventory_grid.detach().cpu().numpy(),
                    implied_residual.detach().cpu().numpy(),
                    linewidth=2.0,
                )
                axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
                axis.set_title(f"S={spot_value:.0f}, tau={tau:.3f}")
                axis.grid(alpha=0.25)
                if row_idx == len(slice_times) - 1:
                    axis.set_xlabel("Current inventory")
                if col_idx == 0:
                    axis.set_ylabel("Implied residual")

                for inventory_value, implied_residual_value, deep_delta_value, bs_delta_value, deep_correction_value in zip(
                    inventory_grid.detach().cpu().numpy(),
                    implied_residual.detach().cpu().numpy(),
                    deep_delta.detach().cpu().numpy(),
                    state.bs_delta.detach().cpu().numpy(),
                    deep_correction.detach().cpu().numpy(),
                    strict=True,
                ):
                    rows.append(
                        {
                            "t": float(t),
                            "time_to_maturity": float(tau),
                            "spot": float(spot_value),
                            "inventory": float(inventory_value),
                            RESPONSE_COLUMN: float(implied_residual_value),
                            TARGET_COLUMN: float(deep_delta_value),
                            "bs_delta": float(bs_delta_value),
                            CORRECTION_ALIAS_COLUMN: float(deep_correction_value),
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
        "analysis_kind": ANALYSIS_KIND,
        "target_policy": "deep",
        "response_column": RESPONSE_COLUMN,
        "target_delta_column": TARGET_COLUMN,
        "consistency_relation": CONSISTENCY_RELATION,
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


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="implied_residual_mapping_analysis",
)
def main(cfg: DictConfig) -> None:
    analysis_config = residual_analysis._config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    source_run_dir = residual_analysis._resolve_source_run_dir(analysis_config.source_run_dir)
    run_config, initial_cash, _ = _load_source_summary(source_run_dir)
    device_name = analysis_config.device if analysis_config.device != "source" else run_config.device
    device = _resolve_device(device_name)
    control_grid = _make_control_grid(run_config, device)

    _, state_enricher, deep_policy, _ = _load_policy_suite(
        source_run_dir=source_run_dir,
        run_config=run_config,
        initial_cash=initial_cash,
        device=device,
    )
    implied_residual_policy = ImpliedResidualPolicy(
        benchmark_policy=BSDeltaPolicy().to(device),
        deep_policy=deep_policy,
    ).to(device)
    implied_residual_policy.eval()
    feature_names = residual_analysis._feature_names(implied_residual_policy.feature_builder)
    feature_columns = residual_analysis._feature_columns(feature_names)
    feature_groups = residual_analysis._feature_group_specs(feature_names)
    feature_group_columns = {
        group_name: [
            residual_analysis._feature_column_name(feature_name)
            for feature_name in group_features
        ]
        for group_name, group_features in feature_groups.items()
    }

    feature_frame, consistency_summary = _collect_on_policy_feature_frame(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        deep_policy=implied_residual_policy,
        state_enricher=state_enricher,
        device=device,
    )
    compat_feature_frame = _compat_response_frame(feature_frame)
    compat_feature_frame.to_csv(output_dir / "on_policy_feature_frame.csv", index=False)

    summary_columns = list(feature_columns) + [
        RESPONSE_COLUMN,
        TARGET_COLUMN,
        CORRECTION_ALIAS_COLUMN,
        "trade_to_target",
    ]
    feature_summary = residual_analysis._feature_summary_table(feature_frame, summary_columns)
    feature_summary.to_csv(output_dir / "feature_summary.csv", index=False)

    univariate_summary = residual_analysis._univariate_explanatory_power(
        feature_frame,
        response=RESPONSE_COLUMN,
        predictors=feature_columns,
    ).sort_values("r2", ascending=False)
    univariate_summary["feature"] = univariate_summary["predictor"].str.removeprefix("feature_")
    univariate_summary["predictor"] = univariate_summary["feature"]
    univariate_summary.to_csv(output_dir / "univariate_explanatory_power.csv", index=False)

    multivariate_summary, coefficient_summary = residual_analysis._multivariate_explanatory_power(
        feature_frame,
        response=RESPONSE_COLUMN,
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

    profile_table = residual_analysis._quantile_profile_table(
        compat_feature_frame,
        feature_names=feature_columns,
        num_bins=analysis_config.feature_num_bins,
    )
    profile_table["feature"] = profile_table["feature"].str.removeprefix("feature_")
    profile_table["mean_implied_residual"] = profile_table["mean_correction"]
    profile_table["mean_abs_implied_residual"] = profile_table["mean_abs_correction"]
    profile_table["mean_deep_delta"] = profile_table["mean_residual_delta"]
    profile_table.to_csv(output_dir / "feature_quantile_profiles.csv", index=False)

    residual_analysis._plot_feature_profiles(
        profile_table=profile_table,
        feature_names=feature_names,
        output_path=output_dir / "feature_response_profiles.png",
    )
    residual_analysis._plot_feature_pair_heatmaps(
        frame=compat_feature_frame,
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
    on_policy_inventory_profile = residual_analysis._build_representative_inventory_profile(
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
        deep_policy=implied_residual_policy,
        state_enricher=state_enricher,
        device=device,
    )
    compat_zero_inventory_surface = _compat_response_frame(zero_inventory_surface)
    compat_zero_inventory_surface.to_csv(output_dir / "zero_inventory_surface.csv", index=False)
    residual_analysis._plot_zero_inventory_correction_heatmap(
        surface_frame=compat_zero_inventory_surface,
        output_path=output_dir / "zero_inventory_correction_heatmap.png",
        title="Implied residual at inventory = 0",
    )
    slice_times = residual_analysis._select_time_slice_values(
        control_grid,
        analysis_config.surface_num_time_slices,
        run_config.maturity,
    )
    residual_analysis._plot_zero_inventory_delta_slices(
        surface_frame=compat_zero_inventory_surface,
        slice_times=slice_times,
        output_path=output_dir / "zero_inventory_delta_slices.png",
        residual_label="Deep hedge",
        correction_label="Implied residual",
    )
    if not on_policy_inventory_profile.empty:
        on_policy_inventory_surface = _build_on_policy_inventory_surface(
            run_config=run_config,
            analysis_config=analysis_config,
            control_grid=control_grid,
            representative_variances=representative_variances,
            inventory_profile=on_policy_inventory_profile,
            deep_policy=implied_residual_policy,
            state_enricher=state_enricher,
            device=device,
        )
        compat_on_policy_inventory_surface = _compat_response_frame(on_policy_inventory_surface)
        compat_on_policy_inventory_surface.to_csv(
            output_dir / "on_policy_inventory_surface.csv",
            index=False,
        )
        residual_analysis._plot_zero_inventory_correction_heatmap(
            surface_frame=compat_on_policy_inventory_surface,
            output_path=output_dir / "on_policy_inventory_correction_heatmap.png",
            title="Implied residual at representative on-policy inventory",
        )
        residual_analysis._plot_zero_inventory_delta_slices(
            surface_frame=compat_on_policy_inventory_surface,
            slice_times=slice_times,
            output_path=output_dir / "on_policy_inventory_delta_slices.png",
            residual_label="Deep hedge (on-policy inventory)",
            correction_label="Implied residual (on-policy inventory)",
        )

    inventory_response = _plot_inventory_implied_residual_slices(
        run_config=run_config,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        deep_policy=implied_residual_policy,
        state_enricher=state_enricher,
        device=device,
        output_path=output_dir / "inventory_correction_slices.png",
    )
    if not inventory_response.empty:
        compat_inventory_response = _compat_response_frame(inventory_response)
        compat_inventory_response.to_csv(output_dir / "inventory_correction_slices.csv", index=False)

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
    print(f"Implied residual mapping output dir: {output_dir}")
    print()
    print("Configured deep-policy features:")
    print(", ".join(feature_names))
    print()
    print(f"Implied residual relation: {RESPONSE_COLUMN} = bs_delta - deep_delta")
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
