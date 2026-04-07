from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
import pandas as pd
from omegaconf import DictConfig
import torch
from tabulate import tabulate

try:
    import residual_mapping_analysis as residual_analysis
    from down_and_out_put_diagnostics import (
        BarrierBenchmarkInfo,
        _load_policy_suite,
        _load_source_summary,
        _resolve_source_run_dir,
        _save_resolved_config,
    )
    from european_put_mvp import (
        _make_control_grid,
        _make_model,
        _resolve_device,
    )
except ModuleNotFoundError:
    from experiments import residual_mapping_analysis as residual_analysis
    from experiments.down_and_out_put_diagnostics import (
        BarrierBenchmarkInfo,
        _load_policy_suite,
        _load_source_summary,
        _resolve_source_run_dir,
        _save_resolved_config,
    )
    from experiments.european_put_mvp import (
        _make_control_grid,
        _make_model,
        _resolve_device,
    )
from reshedge.products.down_and_out_european_put import DownAndOutEuropeanPut
from reshedge.simulation.simulation_state import SimulationState


def _regime_mask(frame: pd.DataFrame, regime: str) -> pd.Series:
    alive = frame["barrier_alive"] > 0.5
    if regime == "all":
        return pd.Series(np.ones(frame.shape[0], dtype=bool), index=frame.index)
    if regime == "alive":
        return alive
    if regime == "dead":
        return ~alive
    raise ValueError(f"Unknown regime: {regime}")


def _candidate_pairs(regime: str) -> list[tuple[str, str]]:
    if regime == "dead":
        return [
            ("inventory", "spot"),
            ("inventory", "time_to_maturity"),
            ("spot", "time_to_maturity"),
            ("log_moneyness", "time_to_maturity"),
        ]
    return [
        ("bs_delta", "implied_vol"),
        ("log_moneyness", "time_to_maturity"),
        ("inventory", "bs_delta"),
        ("spot", "time_to_maturity"),
    ]


def _active_feature_names(feature_names: list[str], *, regime: str) -> list[str]:
    if regime == "all":
        return list(feature_names)
    return [name for name in feature_names if name != "barrier_alive"]


def _regime_summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total_count = max(int(frame.shape[0]), 1)
    for regime in ("all", "alive", "dead"):
        subset = frame.loc[_regime_mask(frame, regime)]
        if subset.empty:
            continue
        rows.append(
            {
                "regime": regime,
                "count": int(subset.shape[0]),
                "share": float(subset.shape[0] / total_count),
                "mean_abs_correction": float(subset["residual_correction"].abs().mean()),
                "mean_abs_trade_to_target": float(subset["trade_to_target"].abs().mean()),
                "mean_abs_inventory": float(subset["inventory"].abs().mean()),
                "mean_abs_residual_delta": float(subset["residual_delta"].abs().mean()),
                "mean_abs_bs_delta": float(subset["bs_delta"].abs().mean()),
                "mean_abs_consistency_gap": float(subset["consistency_gap"].abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def _collect_on_policy_feature_frame(
    *,
    run_config,
    benchmark_info: BarrierBenchmarkInfo,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    residual_policy,
    state_enricher,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, float]]:
    product = DownAndOutEuropeanPut(
        maturity=run_config.maturity,
        strike=benchmark_info.strike,
        barrier=benchmark_info.barrier,
    ).to(device)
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
    feature_names = residual_analysis._feature_names(feature_builder)
    feature_columns = residual_analysis._feature_columns(feature_names)

    rows: list[pd.DataFrame] = []
    max_abs_consistency_gap = 0.0
    mean_abs_consistency_gap_numerator = 0.0
    consistency_count = 0

    barrier_tensor = torch.tensor(
        benchmark_info.barrier,
        device=device,
        dtype=torch.float32,
    )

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
                running_min_spot = simulation.spot[:, : grid_index + 1].amin(dim=1)
                barrier_alive = running_min_spot > barrier_tensor.to(
                    device=spot_t.device,
                    dtype=spot_t.dtype,
                )
                log_return = torch.zeros_like(spot_t)
                if decision_idx > 0:
                    log_return = torch.log(spot_t / previous_spot)

                state = SimulationState(
                    spot=spot_t,
                    spot_previous=previous_spot,
                    running_min_spot=running_min_spot,
                    barrier_alive=barrier_alive,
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
                        "running_min_spot": running_min_spot.detach().cpu().numpy(),
                        "barrier_alive": barrier_alive.to(dtype=spot_t.dtype).detach().cpu().numpy(),
                        "barrier_gap": (
                            running_min_spot - benchmark_info.barrier
                        ).detach().cpu().numpy(),
                        "log_moneyness": torch.log(
                            spot_t / benchmark_info.strike
                        ).detach().cpu().numpy(),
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


def _spot_grid_for_regime(
    *,
    run_config,
    analysis_config: residual_analysis.ResidualMappingConfig,
    barrier: float,
    alive_state: bool,
    device: torch.device,
) -> torch.Tensor:
    lower = analysis_config.surface_spot_min_mult * run_config.strike
    upper = analysis_config.surface_spot_max_mult * run_config.strike
    if alive_state:
        lower = max(lower, barrier * 1.001)
    return torch.linspace(
        lower,
        upper,
        analysis_config.surface_spot_points,
        device=device,
        dtype=torch.float32,
    )


def _running_min_for_regime(
    *,
    spot_grid: torch.Tensor,
    barrier: float,
    alive_state: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if alive_state:
        running_min = torch.full_like(spot_grid, barrier * 1.001)
        return running_min, torch.ones_like(spot_grid, dtype=torch.bool)
    running_min = torch.full_like(spot_grid, barrier * 0.999)
    return running_min, torch.zeros_like(spot_grid, dtype=torch.bool)


def _build_inventory_surface(
    *,
    run_config,
    benchmark_info: BarrierBenchmarkInfo,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    inventory_profile: pd.DataFrame | None,
    residual_policy,
    state_enricher,
    device: torch.device,
    inventory_source: str,
    alive_state: bool,
) -> pd.DataFrame:
    spot_grid = _spot_grid_for_regime(
        run_config=run_config,
        analysis_config=analysis_config,
        barrier=benchmark_info.barrier,
        alive_state=alive_state,
        device=device,
    )
    feature_builder = residual_policy.feature_builder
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
            running_min_spot, barrier_alive = _running_min_for_regime(
                spot_grid=spot_grid,
                barrier=benchmark_info.barrier,
                alive_state=alive_state,
            )
            state = SimulationState(
                spot=spot_grid,
                spot_previous=spot_grid,
                running_min_spot=running_min_spot,
                barrier_alive=barrier_alive,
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
                    "running_min_spot": running_min_spot.detach().cpu().numpy(),
                    "barrier_alive": barrier_alive.to(dtype=spot_grid.dtype).detach().cpu().numpy(),
                    "barrier_gap": (
                        running_min_spot - benchmark_info.barrier
                    ).detach().cpu().numpy(),
                    "log_moneyness": torch.log(
                        spot_grid / benchmark_info.strike
                    ).detach().cpu().numpy(),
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


def _plot_inventory_correction_slices(
    *,
    run_config,
    benchmark_info: BarrierBenchmarkInfo,
    analysis_config: residual_analysis.ResidualMappingConfig,
    control_grid,
    representative_variances: pd.Series,
    residual_policy,
    state_enricher,
    device: torch.device,
    output_path: Path,
    alive_state: bool,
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
    slice_times = residual_analysis._select_time_slice_values(
        control_grid,
        analysis_config.inventory_response_num_time_slices,
        run_config.maturity,
    )
    rows: list[dict[str, float]] = []
    fig, axes = residual_analysis.plt.subplots(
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

            for col_idx, raw_spot_value in enumerate(analysis_config.inventory_response_spots):
                spot_value = float(raw_spot_value)
                if alive_state:
                    spot_value = max(spot_value, benchmark_info.barrier * 1.001)
                spot = torch.full_like(inventory_grid, spot_value)
                running_min_spot, barrier_alive = _running_min_for_regime(
                    spot_grid=spot,
                    barrier=benchmark_info.barrier,
                    alive_state=alive_state,
                )
                state = SimulationState(
                    spot=spot,
                    spot_previous=spot,
                    running_min_spot=running_min_spot,
                    barrier_alive=barrier_alive,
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
                regime_label = "alive" if alive_state else "dead"
                axis.set_title(f"{regime_label}, S={spot_value:.0f}, tau={tau:.3f}")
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
                            "regime": regime_label,
                            "t": float(t),
                            "time_to_maturity": float(tau),
                            "spot": float(spot_value),
                            "inventory": float(inventory_value),
                            "residual_correction": float(correction_value),
                        }
                    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    residual_analysis.plt.close(fig)
    return pd.DataFrame(rows)


def _write_diagnostic_suite(
    *,
    frame: pd.DataFrame,
    feature_names: list[str],
    output_dir: Path,
    analysis_config: residual_analysis.ResidualMappingConfig,
    regime: str,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    active_feature_names = _active_feature_names(feature_names, regime=regime)
    feature_columns = residual_analysis._feature_columns(active_feature_names)
    feature_groups = residual_analysis._feature_group_specs(active_feature_names)
    feature_group_columns = {
        group_name: residual_analysis._feature_columns(group_features)
        for group_name, group_features in feature_groups.items()
    }

    summary_columns = list(feature_columns) + [
        "residual_correction",
        "residual_delta",
        "trade_to_target",
    ]
    residual_analysis._feature_summary_table(frame, summary_columns).to_csv(
        output_dir / "feature_summary.csv",
        index=False,
    )

    if feature_columns:
        univariate_summary = residual_analysis._univariate_explanatory_power(
            frame,
            response="residual_correction",
            predictors=feature_columns,
        ).sort_values("r2", ascending=False)
        univariate_summary["feature"] = univariate_summary["predictor"].str.removeprefix("feature_")
        univariate_summary["predictor"] = univariate_summary["feature"]
        univariate_summary.to_csv(output_dir / "univariate_explanatory_power.csv", index=False)

        multivariate_summary, coefficient_summary = residual_analysis._multivariate_explanatory_power(
            frame,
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
        coefficient_summary["feature"] = coefficient_summary["predictor"].str.removeprefix(
            "feature_"
        )
        multivariate_summary.sort_values("r2", ascending=False).to_csv(
            output_dir / "multivariate_explanatory_power.csv",
            index=False,
        )
        coefficient_summary.to_csv(output_dir / "multivariate_coefficients.csv", index=False)

        profile_table = residual_analysis._quantile_profile_table(
            frame,
            feature_names=feature_columns,
            num_bins=analysis_config.feature_num_bins,
        )
        profile_table["feature"] = profile_table["feature"].str.removeprefix("feature_")
        profile_table.to_csv(output_dir / "feature_quantile_profiles.csv", index=False)
        residual_analysis._plot_feature_profiles(
            profile_table=profile_table,
            feature_names=active_feature_names,
            output_path=output_dir / "feature_response_profiles.png",
        )
    else:
        univariate_summary = pd.DataFrame(columns=["feature", "r2", "correlation"])

    residual_analysis._plot_feature_pair_heatmaps(
        frame=frame,
        candidate_pairs=_candidate_pairs(regime),
        gridsize=analysis_config.pair_heatmap_gridsize,
        output_path=output_dir / "feature_pair_heatmaps.png",
    )
    return univariate_summary


def _write_summary_json(
    *,
    output_path: Path,
    source_run_dir: Path,
    feature_names: list[str],
    consistency_summary: dict[str, float],
    regime_summary: pd.DataFrame,
    top_univariate_rows: list[dict[str, Any]],
) -> None:
    payload = {
        "source_run_dir": str(source_run_dir),
        "feature_names": feature_names,
        "consistency_summary": consistency_summary,
        "regime_summary": regime_summary.to_dict(orient="records"),
        "top_univariate_explanatory_power": top_univariate_rows,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="down_and_out_residual_mapping_analysis",
)
def main(cfg: DictConfig) -> None:
    analysis_config = residual_analysis._config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    source_run_dir = _resolve_source_run_dir(analysis_config.source_run_dir)
    run_config, initial_cash, benchmark_info, _ = _load_source_summary(source_run_dir)
    device_name = analysis_config.device if analysis_config.device != "source" else run_config.device
    device = _resolve_device(device_name)
    control_grid = _make_control_grid(run_config, device)

    _, state_enricher, _, residual_policy = _load_policy_suite(
        source_run_dir=source_run_dir,
        run_config=run_config,
        benchmark_info=benchmark_info,
        initial_cash=initial_cash,
        device=device,
    )
    residual_policy.eval()
    feature_names = residual_analysis._feature_names(residual_policy.feature_builder)

    feature_frame, consistency_summary = _collect_on_policy_feature_frame(
        run_config=run_config,
        benchmark_info=benchmark_info,
        analysis_config=analysis_config,
        control_grid=control_grid,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
    )
    feature_frame.to_csv(output_dir / "on_policy_feature_frame.csv", index=False)

    regime_summary = _regime_summary_table(feature_frame)
    regime_summary.to_csv(output_dir / "regime_summary.csv", index=False)

    overall_univariate = _write_diagnostic_suite(
        frame=feature_frame,
        feature_names=feature_names,
        output_dir=output_dir,
        analysis_config=analysis_config,
        regime="all",
    )
    for regime in ("alive", "dead"):
        regime_frame = feature_frame.loc[_regime_mask(feature_frame, regime)].copy()
        if regime_frame.empty:
            continue
        _write_diagnostic_suite(
            frame=regime_frame,
            feature_names=feature_names,
            output_dir=output_dir / regime,
            analysis_config=analysis_config,
            regime=regime,
        )

    representative_variances = (
        feature_frame.groupby("t", as_index=True)["variance"].median().sort_index()
    )
    alive_frame = feature_frame.loc[_regime_mask(feature_frame, "alive")].copy()
    dead_frame = feature_frame.loc[_regime_mask(feature_frame, "dead")].copy()

    alive_inventory_profile = residual_analysis._build_representative_inventory_profile(
        feature_frame=alive_frame,
        control_grid=control_grid,
        maturity=run_config.maturity,
        num_bins=analysis_config.on_policy_inventory_num_bins,
    )
    if not alive_inventory_profile.empty:
        alive_inventory_profile.to_csv(output_dir / "on_policy_inventory_profile.csv", index=False)

    zero_inventory_surface = _build_inventory_surface(
        run_config=run_config,
        benchmark_info=benchmark_info,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        inventory_profile=None,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        inventory_source="zero_inventory",
        alive_state=True,
    )
    zero_inventory_surface.to_csv(output_dir / "zero_inventory_surface.csv", index=False)
    residual_analysis._plot_zero_inventory_correction_heatmap(
        surface_frame=zero_inventory_surface,
        output_path=output_dir / "zero_inventory_correction_heatmap.png",
        title="Residual correction at inventory = 0 (alive states)",
    )
    slice_times = residual_analysis._select_time_slice_values(
        control_grid,
        analysis_config.surface_num_time_slices,
        run_config.maturity,
    )
    residual_analysis._plot_zero_inventory_delta_slices(
        surface_frame=zero_inventory_surface,
        slice_times=slice_times,
        output_path=output_dir / "zero_inventory_delta_slices.png",
        residual_label="Residual target (alive)",
        correction_label="Correction (alive)",
    )
    if not alive_inventory_profile.empty:
        on_policy_inventory_surface = _build_inventory_surface(
            run_config=run_config,
            benchmark_info=benchmark_info,
            analysis_config=analysis_config,
            control_grid=control_grid,
            representative_variances=representative_variances,
            inventory_profile=alive_inventory_profile,
            residual_policy=residual_policy,
            state_enricher=state_enricher,
            device=device,
            inventory_source="median_on_policy_inventory_alive",
            alive_state=True,
        )
        on_policy_inventory_surface.to_csv(
            output_dir / "on_policy_inventory_surface.csv",
            index=False,
        )
        residual_analysis._plot_zero_inventory_correction_heatmap(
            surface_frame=on_policy_inventory_surface,
            output_path=output_dir / "on_policy_inventory_correction_heatmap.png",
            title="Residual correction at representative on-policy inventory (alive states)",
        )
        residual_analysis._plot_zero_inventory_delta_slices(
            surface_frame=on_policy_inventory_surface,
            slice_times=slice_times,
            output_path=output_dir / "on_policy_inventory_delta_slices.png",
            residual_label="Residual target (alive, on-policy inventory)",
            correction_label="Correction (alive, on-policy inventory)",
        )

    dead_zero_inventory_surface = _build_inventory_surface(
        run_config=run_config,
        benchmark_info=benchmark_info,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        inventory_profile=None,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        inventory_source="zero_inventory",
        alive_state=False,
    )
    dead_zero_inventory_surface.to_csv(output_dir / "dead_zero_inventory_surface.csv", index=False)
    residual_analysis._plot_zero_inventory_correction_heatmap(
        surface_frame=dead_zero_inventory_surface,
        output_path=output_dir / "dead_zero_inventory_correction_heatmap.png",
        title="Residual correction at inventory = 0 (dead states)",
    )
    residual_analysis._plot_zero_inventory_delta_slices(
        surface_frame=dead_zero_inventory_surface,
        slice_times=slice_times,
        output_path=output_dir / "dead_zero_inventory_delta_slices.png",
        residual_label="Residual target (dead)",
        correction_label="Correction (dead)",
    )
    if not dead_frame.empty:
        dead_inventory_profile = residual_analysis._build_representative_inventory_profile(
            feature_frame=dead_frame,
            control_grid=control_grid,
            maturity=run_config.maturity,
            num_bins=analysis_config.on_policy_inventory_num_bins,
        )
        if not dead_inventory_profile.empty:
            dead_inventory_profile.to_csv(
                output_dir / "dead_on_policy_inventory_profile.csv",
                index=False,
            )
            dead_inventory_surface = _build_inventory_surface(
                run_config=run_config,
                benchmark_info=benchmark_info,
                analysis_config=analysis_config,
                control_grid=control_grid,
                representative_variances=representative_variances,
                inventory_profile=dead_inventory_profile,
                residual_policy=residual_policy,
                state_enricher=state_enricher,
                device=device,
                inventory_source="median_on_policy_inventory_dead",
                alive_state=False,
            )
            dead_inventory_surface.to_csv(
                output_dir / "dead_on_policy_inventory_surface.csv",
                index=False,
            )
            residual_analysis._plot_zero_inventory_correction_heatmap(
                surface_frame=dead_inventory_surface,
                output_path=output_dir / "dead_on_policy_inventory_correction_heatmap.png",
                title="Residual correction at representative on-policy inventory (dead states)",
            )
            residual_analysis._plot_zero_inventory_delta_slices(
                surface_frame=dead_inventory_surface,
                slice_times=slice_times,
                output_path=output_dir / "dead_on_policy_inventory_delta_slices.png",
                residual_label="Residual target (dead, on-policy inventory)",
                correction_label="Correction (dead, on-policy inventory)",
            )

    inventory_response = _plot_inventory_correction_slices(
        run_config=run_config,
        benchmark_info=benchmark_info,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        output_path=output_dir / "inventory_correction_slices.png",
        alive_state=True,
    )
    if not inventory_response.empty:
        inventory_response.to_csv(output_dir / "inventory_correction_slices.csv", index=False)
    dead_inventory_response = _plot_inventory_correction_slices(
        run_config=run_config,
        benchmark_info=benchmark_info,
        analysis_config=analysis_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        device=device,
        output_path=output_dir / "dead_inventory_correction_slices.png",
        alive_state=False,
    )
    if not dead_inventory_response.empty:
        dead_inventory_response.to_csv(
            output_dir / "dead_inventory_correction_slices.csv",
            index=False,
        )

    _write_summary_json(
        output_path=output_dir / "analysis_summary.json",
        source_run_dir=source_run_dir,
        feature_names=feature_names,
        consistency_summary=consistency_summary,
        regime_summary=regime_summary,
        top_univariate_rows=overall_univariate[["feature", "r2", "correlation"]]
        .head(5)
        .to_dict(orient="records"),
    )

    print(f"Source run dir: {source_run_dir}")
    print("\nBarrier regime summary:")
    print(tabulate(regime_summary, headers="keys", tablefmt="github", floatfmt=".6f"))
    print("\nTop univariate explanatory power (overall):")
    print(
        tabulate(
            overall_univariate.head(10),
            headers="keys",
            tablefmt="github",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
