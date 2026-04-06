from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from tabulate import tabulate
import torch

from european_put_mvp import _concat_hedge_results, _make_model
import paper_suite_common as common
from reshedge.simulation.simulation_state import SimulationState


POLICY_DISPLAY_NAMES = {
    "bs_delta": "BS delta",
    "deep": "Deep",
    "residual": "Residual",
}

POLICY_COLORS = {
    "bs_delta": "#1f77b4",
    "deep": "#ff7f0e",
    "residual": "#2ca02c",
}


@dataclass(frozen=True, slots=True)
class PnLDecompositionConfig:
    weekly_suite_dir: str
    device: str
    policies: tuple[str, ...]
    delta_bucket_edges: tuple[float, ...]
    tail_probability: float


def _config_from_hydra(cfg: DictConfig) -> PnLDecompositionConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_policies = resolved.get("policies", ["bs_delta", "deep", "residual"])
    raw_delta_edges = resolved.get("delta_bucket_edges", [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0])
    if not isinstance(raw_policies, list) or not raw_policies:
        raise ValueError("policies must be a non-empty list.")
    if not isinstance(raw_delta_edges, list) or len(raw_delta_edges) < 2:
        raise ValueError("delta_bucket_edges must contain at least two values.")
    return PnLDecompositionConfig(
        weekly_suite_dir=str(resolved.get("weekly_suite_dir", "")),
        device=str(resolved.get("device", "source")),
        policies=tuple(str(value) for value in raw_policies),
        delta_bucket_edges=tuple(float(value) for value in raw_delta_edges),
        tail_probability=float(resolved.get("tail_probability", 0.05)),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _format_interval_labels(edges: tuple[float, ...]) -> list[str]:
    labels: list[str] = []
    for left, right in zip(edges[:-1], edges[1:]):
        labels.append(f"[{left:.1f}, {right:.1f}]")
    return labels


def _tail_mean(values: torch.Tensor, quantile: float) -> float:
    cutoff = torch.quantile(values, quantile)
    tail = values[values <= cutoff]
    return float(tail.mean().item())


def _iterate_batches(bundle: common.LoadedRunBundle):
    master_grid = bundle.control_grid.merge(bundle.engines["bs_delta"].product.get_timegrid())
    decision_indices = master_grid.find_times_in_grid(bundle.control_grid.time_grid)
    maturity_index = int(
        master_grid.find_times_in_grid(
            torch.tensor(
                [bundle.run_config.maturity],
                device=bundle.device,
                dtype=master_grid.time_grid.dtype,
            )
        ).item()
    )
    num_batches, batch_size, seed_offset = common.reevaluation_settings(bundle.run_config)

    for engine in bundle.engines.values():
        engine.bind(bundle.control_grid)
        engine.policy.eval()

    for batch_idx in range(num_batches):
        seed = bundle.run_config.seed + seed_offset + batch_idx
        model = _make_model(bundle.run_config, bundle.device)
        model.bind(master_grid)
        generator = torch.Generator(device=bundle.device.type).manual_seed(seed)
        simulation = model.simulate(batch_size=batch_size, generator=generator)
        hedge_results = {}
        with torch.no_grad():
            for policy_name, engine in bundle.engines.items():
                hedge_results[policy_name] = engine.run(simulation)
        yield simulation, hedge_results, decision_indices, maturity_index


def _component_frame(
    *,
    bundle: common.LoadedRunBundle,
    policy_name: str,
    simulation,
    hedge_result,
    decision_indices: torch.Tensor,
    maturity_index: int,
) -> pd.DataFrame:
    decision_spots = simulation.spot[:, decision_indices]
    final_spot = simulation.spot[:, maturity_index]

    trading_cashflow_path = -(hedge_result.trade_path[:, :-1] * decision_spots)
    liquidation_cashflow = -(hedge_result.trade_path[:, -1] * final_spot)
    trading_cashflow = trading_cashflow_path.sum(dim=1)
    trading_cost = hedge_result.transaction_cost_path[:, :-1].sum(dim=1)
    liquidation_cost = hedge_result.transaction_cost_path[:, -1]
    total_cost = hedge_result.transaction_cost_path.sum(dim=1)
    pre_liquidation_inventory = hedge_result.inventory_path[:, -2]
    gross_hedging_pnl = (
        bundle.initial_cash
        + trading_cashflow
        + liquidation_cashflow
        - hedge_result.payoff
    )
    reconstruction_gap = (
        bundle.initial_cash
        + trading_cashflow
        + liquidation_cashflow
        - total_cost
        - hedge_result.payoff
        - hedge_result.pnl
    )

    return pd.DataFrame(
        {
            "policy_name": policy_name,
            "initial_cash": np.full(hedge_result.pnl.shape[0], bundle.initial_cash, dtype=float),
            "payoff": hedge_result.payoff.detach().cpu().numpy(),
            "trading_cashflow": trading_cashflow.detach().cpu().numpy(),
            "liquidation_cashflow": liquidation_cashflow.detach().cpu().numpy(),
            "trading_cost": trading_cost.detach().cpu().numpy(),
            "liquidation_cost": liquidation_cost.detach().cpu().numpy(),
            "total_cost": total_cost.detach().cpu().numpy(),
            "gross_hedging_pnl": gross_hedging_pnl.detach().cpu().numpy(),
            "net_pnl": hedge_result.pnl.detach().cpu().numpy(),
            "terminal_wealth": hedge_result.terminal_wealth.detach().cpu().numpy(),
            "pre_liquidation_inventory": pre_liquidation_inventory.detach().cpu().numpy(),
            "abs_pre_liquidation_inventory": pre_liquidation_inventory.abs().detach().cpu().numpy(),
            "reconstruction_gap": reconstruction_gap.detach().cpu().numpy(),
        }
    )


def _summary_row(
    *,
    bundle: common.LoadedRunBundle,
    policy_name: str,
    pooled_result,
    component_frame: pd.DataFrame,
) -> dict[str, Any]:
    net_pnl = pooled_result.pnl.detach().cpu()
    gross_pnl = torch.tensor(
        component_frame["gross_hedging_pnl"].to_numpy(dtype=np.float32)
    )
    mean_hedge_cashflow = float(
        component_frame["trading_cashflow"].mean()
        + component_frame["liquidation_cashflow"].mean()
    )
    return {
        "policy_name": policy_name,
        "risk": float(bundle.risk_measure.evaluate(pooled_result).item()),
        "initial_cash": float(bundle.initial_cash),
        "mean_payoff": float(component_frame["payoff"].mean()),
        "mean_hedge_cashflow": mean_hedge_cashflow,
        "mean_trading_cashflow": float(component_frame["trading_cashflow"].mean()),
        "mean_liquidation_cashflow": float(component_frame["liquidation_cashflow"].mean()),
        "mean_trading_cost": float(component_frame["trading_cost"].mean()),
        "mean_liquidation_cost": float(component_frame["liquidation_cost"].mean()),
        "mean_total_cost": float(component_frame["total_cost"].mean()),
        "mean_abs_pre_liquidation_inventory": float(
            component_frame["abs_pre_liquidation_inventory"].mean()
        ),
        "gross_mean_pnl": float(component_frame["gross_hedging_pnl"].mean()),
        "gross_pnl_std": float(component_frame["gross_hedging_pnl"].std(ddof=0)),
        "net_mean_pnl": float(component_frame["net_pnl"].mean()),
        "net_pnl_std": float(component_frame["net_pnl"].std(ddof=0)),
        "net_pnl_q01": float(torch.quantile(net_pnl, 0.01).item()),
        "net_pnl_q05": float(torch.quantile(net_pnl, 0.05).item()),
        "net_pnl_es01": _tail_mean(net_pnl, 0.01),
        "net_pnl_es05": _tail_mean(net_pnl, 0.05),
        "gross_pnl_q01": float(torch.quantile(gross_pnl, 0.01).item()),
        "gross_pnl_q05": float(torch.quantile(gross_pnl, 0.05).item()),
        "gross_pnl_es01": _tail_mean(gross_pnl, 0.01),
        "gross_pnl_es05": _tail_mean(gross_pnl, 0.05),
        "max_abs_reconstruction_gap": float(
            component_frame["reconstruction_gap"].abs().max()
        ),
    }


def _plot_mean_components(
    *,
    frame: pd.DataFrame,
    objective_label: str,
    output_path: Path,
) -> None:
    policies = list(frame["policy_name"])
    components = [
        ("initial_cash", "Initial cash", lambda values: values),
        ("mean_hedge_cashflow", "Hedge cashflow", lambda values: values),
        ("mean_payoff", "-Option payoff", lambda values: -values),
        ("mean_total_cost", "-Transaction cost", lambda values: -values),
        ("net_mean_pnl", "Net PnL", lambda values: values),
    ]
    component_colors = {
        "Initial cash": "#1f77b4",
        "Hedge cashflow": "#ff7f0e",
        "-Option payoff": "#2ca02c",
        "-Transaction cost": "#d62728",
        "Net PnL": "#9467bd",
    }
    x = np.arange(len(policies), dtype=float)
    width = 0.14

    fig, (axis_top, axis_bottom) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.0),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.2]},
        constrained_layout=True,
    )

    transformed: dict[str, np.ndarray] = {}
    small_labels = {"Hedge cashflow", "-Transaction cost", "Net PnL"}
    for idx, (column, label, transform) in enumerate(components):
        values = transform(frame[column].to_numpy(dtype=float))
        transformed[label] = values
        offset = (idx - (len(components) - 1) / 2.0) * width
        color = component_colors[label]
        axis_top.bar(x + offset, values, width=width, label=label, color=color)
        if label in small_labels:
            axis_bottom.bar(x + offset, values, width=width, color=color)

    large_scale_values = np.concatenate(
        [transformed["Initial cash"], transformed["-Option payoff"]]
    )
    small_scale_values = np.concatenate(
        [
            transformed["Hedge cashflow"],
            transformed["-Transaction cost"],
            transformed["Net PnL"],
        ]
    )
    large_bound = 1.08 * max(1.0, float(np.max(np.abs(large_scale_values))))
    small_bound = 1.18 * max(0.05, float(np.max(np.abs(small_scale_values))))

    axis_top.set_ylim(-large_bound, large_bound)
    axis_bottom.set_ylim(-small_bound, small_bound)

    axis_top.set_ylabel("Mean contribution")
    axis_bottom.set_ylabel("Zoom")
    axis_bottom.set_xticks(x)
    axis_bottom.set_xticklabels(policies)
    axis_top.set_title(f"{objective_label}: mean terminal PnL accounting decomposition")

    for axis in (axis_top, axis_bottom):
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        axis.grid(axis="y", alpha=0.25)

    axis_top.spines.bottom.set_visible(False)
    axis_bottom.spines.top.set_visible(False)
    axis_top.tick_params(labeltop=False, bottom=False)
    axis_bottom.xaxis.tick_bottom()

    d = 0.015
    kwargs_top = dict(transform=axis_top.transAxes, color="black", clip_on=False, linewidth=0.9)
    kwargs_bottom = dict(
        transform=axis_bottom.transAxes,
        color="black",
        clip_on=False,
        linewidth=0.9,
    )
    axis_top.plot((-d, +d), (-d, +d), **kwargs_top)
    axis_top.plot((1 - d, 1 + d), (-d, +d), **kwargs_top)
    axis_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs_bottom)
    axis_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs_bottom)

    axis_top.legend(frameon=False, ncol=3, loc="upper center")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_gross_vs_net_dispersion(
    *,
    frame: pd.DataFrame,
    objective_label: str,
    output_path: Path,
) -> None:
    policies = list(frame["policy_name"])
    x = np.arange(len(policies), dtype=float)
    width = 0.32

    fig, axis = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    axis.bar(
        x - width / 2.0,
        frame["gross_pnl_std"].to_numpy(dtype=float),
        width=width,
        label="Gross hedging PnL std",
    )
    axis.bar(
        x + width / 2.0,
        frame["net_pnl_std"].to_numpy(dtype=float),
        width=width,
        label="Net PnL std",
    )
    axis.set_xticks(x)
    axis.set_xticklabels(policies)
    axis.set_ylabel("Standard deviation")
    axis.set_title(f"{objective_label}: gross vs net PnL dispersion")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(values)
    probabilities = np.arange(1, sorted_values.size + 1, dtype=float) / sorted_values.size
    return sorted_values, probabilities


def _plot_net_pnl_distribution(
    *,
    objective_to_net_pnl: dict[str, dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2), constrained_layout=True)
    objective_order = [("mse", "MSE"), ("entropic", "Entropic")]

    for column_idx, (objective_key, objective_label) in enumerate(objective_order):
        full_axis = axes[0, column_idx]
        tail_axis = axes[1, column_idx]
        policy_series = objective_to_net_pnl[objective_key]

        q001_min = min(float(np.quantile(values, 0.001)) for values in policy_series.values())
        q10_max = max(float(np.quantile(values, 0.10)) for values in policy_series.values())
        tail_padding = 0.05 * max(1.0, abs(q001_min), abs(q10_max))

        for policy_name, values in policy_series.items():
            x_values, cdf_values = _ecdf(values)
            label = POLICY_DISPLAY_NAMES[policy_name]
            color = POLICY_COLORS[policy_name]
            full_axis.plot(x_values, cdf_values, linewidth=2.0, color=color, label=label)
            tail_axis.plot(x_values, cdf_values, linewidth=2.0, color=color, label=label)

        full_axis.set_title(f"{objective_label}: empirical CDF")
        full_axis.set_xlabel("Terminal net PnL")
        full_axis.set_ylabel("Probability")
        full_axis.grid(alpha=0.25)

        tail_axis.set_title(f"{objective_label}: left-tail zoom")
        tail_axis.set_xlabel("Terminal net PnL")
        tail_axis.set_ylabel("Probability")
        tail_axis.set_xlim(q001_min - tail_padding, q10_max + tail_padding)
        tail_axis.set_ylim(0.0, 0.10)
        tail_axis.grid(alpha=0.25)

        if column_idx == 0:
            full_axis.legend(frameon=False, loc="lower right")

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _make_state_at_time(
    *,
    bundle: common.LoadedRunBundle,
    simulation,
    grid_index: int,
    previous_grid_index: int,
    time_t: float,
    prev_time: float,
    next_time: float,
    inventory: torch.Tensor,
):
    spot_t = simulation.spot[:, grid_index]
    previous_spot = simulation.spot[:, previous_grid_index]
    log_return = torch.zeros_like(spot_t)
    if grid_index != previous_grid_index:
        log_return = torch.log(spot_t / previous_spot)

    state = SimulationState(
        spot=spot_t,
        spot_previous=previous_spot,
        variance=(simulation.variance[:, grid_index] if simulation.variance is not None else None),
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
        inventory=inventory,
        log_return=log_return,
        t_prev=prev_time,
        t=time_t,
        t_next=next_time,
    )
    if bundle.state_enricher is not None:
        maybe_state = bundle.state_enricher(state)
        if maybe_state is not None:
            state = maybe_state
    return state


def _local_hedge_error_frame(
    *,
    bundle: common.LoadedRunBundle,
    simulation,
    hedge_results: dict[str, Any],
    decision_indices: torch.Tensor,
    maturity_index: int,
) -> pd.DataFrame:
    decision_times = bundle.control_grid.time_grid[
        ~torch.isclose(
            bundle.control_grid.time_grid,
            torch.tensor(
                bundle.run_config.maturity,
                device=bundle.device,
                dtype=bundle.control_grid.time_grid.dtype,
            ),
        )
    ]
    maturity = float(bundle.run_config.maturity)
    next_grid_indices = torch.cat(
        [
            decision_indices[1:],
            torch.tensor([maturity_index], device=decision_indices.device, dtype=decision_indices.dtype),
        ]
    )
    next_times = torch.cat(
        [
            decision_times[1:],
            torch.tensor([maturity], device=decision_times.device, dtype=decision_times.dtype),
        ]
    )

    rows: list[pd.DataFrame] = []
    zero_inventory = torch.zeros(simulation.spot.shape[0], device=bundle.device, dtype=simulation.spot.dtype)
    bs_result = hedge_results["bs_delta"]
    residual_result = hedge_results["residual"]

    with torch.no_grad():
        for decision_idx in range(int(decision_indices.numel())):
            grid_index = int(decision_indices[decision_idx].item())
            next_grid_index = int(next_grid_indices[decision_idx].item())
            time_t = float(decision_times[decision_idx].item())
            next_time = float(next_times[decision_idx].item())
            prev_time = float(decision_times[decision_idx - 1].item()) if decision_idx > 0 else time_t
            previous_grid_index = int(decision_indices[decision_idx - 1].item()) if decision_idx > 0 else grid_index

            common_state = _make_state_at_time(
                bundle=bundle,
                simulation=simulation,
                grid_index=grid_index,
                previous_grid_index=previous_grid_index,
                time_t=time_t,
                prev_time=prev_time,
                next_time=next_time,
                inventory=zero_inventory,
            )
            if common_state.bs_price is None or common_state.bs_delta is None:
                raise RuntimeError(
                    "state_enricher must populate bs_price and bs_delta for local analysis."
                )

            if next_grid_index == maturity_index:
                next_option_value = residual_result.payoff
            else:
                next_state = _make_state_at_time(
                    bundle=bundle,
                    simulation=simulation,
                    grid_index=next_grid_index,
                    previous_grid_index=grid_index,
                    time_t=next_time,
                    prev_time=time_t,
                    next_time=next_time,
                    inventory=zero_inventory,
                )
                if next_state.bs_price is None:
                    raise RuntimeError("state_enricher must populate bs_price for local analysis.")
                next_option_value = next_state.bs_price

            residual_inventory_before = (
                torch.zeros_like(residual_result.inventory_path[:, 0])
                if decision_idx == 0
                else residual_result.inventory_path[:, decision_idx - 1]
            )
            residual_state = replace(common_state, inventory=residual_inventory_before)
            residual_raw_correction = bundle.residual_policy.residual_response(residual_state)
            residual_executed_correction = (
                residual_result.inventory_path[:, decision_idx] - common_state.bs_delta
            )

            spot_change = simulation.spot[:, next_grid_index] - simulation.spot[:, grid_index]
            option_change = next_option_value - common_state.bs_price
            bs_local_error = bs_result.inventory_path[:, decision_idx] * spot_change - option_change
            residual_local_error = (
                residual_result.inventory_path[:, decision_idx] * spot_change - option_change
            )

            rows.append(
                pd.DataFrame(
                    {
                        "decision_idx": decision_idx,
                        "time_to_maturity": maturity - time_t,
                        "bs_delta": common_state.bs_delta.detach().cpu().numpy(),
                        "raw_correction": residual_raw_correction.detach().cpu().numpy(),
                        "abs_raw_correction": residual_raw_correction.abs().detach().cpu().numpy(),
                        "executed_correction": residual_executed_correction.detach().cpu().numpy(),
                        "abs_executed_correction": residual_executed_correction.abs().detach().cpu().numpy(),
                        "correction_constraint_gap": (
                            residual_executed_correction - residual_raw_correction
                        ).detach().cpu().numpy(),
                        "bs_local_error": bs_local_error.detach().cpu().numpy(),
                        "residual_local_error": residual_local_error.detach().cpu().numpy(),
                    }
                )
            )

    return pd.concat(rows, ignore_index=True)


def _bucket_local_hedge_error_summary(
    *,
    frame: pd.DataFrame,
    group_columns: list[str],
    tail_probability: float,
) -> pd.DataFrame:
    tail_label = f"local_es_{int(round(tail_probability * 100)):02d}"
    rows: list[dict[str, Any]] = []
    grouped = frame.groupby(group_columns, observed=True, as_index=False)
    for key, subset in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_columns, key, strict=True))
        bs_errors = subset["bs_local_error"].to_numpy(dtype=float)
        residual_errors = subset["residual_local_error"].to_numpy(dtype=float)
        bs_squared = np.square(bs_errors)
        residual_squared = np.square(residual_errors)
        bs_tail_cutoff = np.quantile(bs_errors, tail_probability)
        residual_tail_cutoff = np.quantile(residual_errors, tail_probability)
        bs_tail = bs_errors[bs_errors <= bs_tail_cutoff]
        residual_tail = residual_errors[residual_errors <= residual_tail_cutoff]
        bs_std = float(bs_errors.std(ddof=0))
        residual_std = float(residual_errors.std(ddof=0))
        bs_mae = float(np.abs(bs_errors).mean())
        residual_mae = float(np.abs(residual_errors).mean())
        bs_q = float(np.quantile(bs_errors, tail_probability))
        residual_q = float(np.quantile(residual_errors, tail_probability))
        row.update(
            {
                "n": int(subset.shape[0]),
                "mean_abs_correction": float(subset["abs_raw_correction"].mean()),
                "mean_abs_executed_correction": float(subset["abs_executed_correction"].mean()),
                "mean_constraint_gap": float(np.abs(subset["correction_constraint_gap"]).mean()),
                "bs_local_mse": float(bs_squared.mean()),
                "residual_local_mse": float(residual_squared.mean()),
                "mse_reduction_pct": 100.0
                * (1.0 - residual_squared.mean() / max(bs_squared.mean(), 1e-12)),
                "bs_local_mae": bs_mae,
                "residual_local_mae": residual_mae,
                "mae_reduction_pct": 100.0 * (1.0 - residual_mae / max(bs_mae, 1e-12)),
                "bs_local_std": bs_std,
                "residual_local_std": residual_std,
                "std_reduction_pct": 100.0 * (1.0 - residual_std / max(bs_std, 1e-12)),
                f"bs_local_q_{int(round(tail_probability * 100)):02d}": bs_q,
                f"residual_local_q_{int(round(tail_probability * 100)):02d}": residual_q,
                f"local_q_{int(round(tail_probability * 100)):02d}_gain": residual_q - bs_q,
                f"bs_{tail_label}": float(bs_tail.mean()),
                f"residual_{tail_label}": float(residual_tail.mean()),
                f"{tail_label}_gain": float(residual_tail.mean() - bs_tail.mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


@hydra.main(version_base="1.3", config_path="../conf", config_name="pnl_decomposition_analysis")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)

    weekly_suite_dir = common.resolve_existing_suite_dir(
        config.weekly_suite_dir,
        prefix="paper_result_suite_weekly",
    )
    main_paths = common.load_main_run_paths(weekly_suite_dir)

    combined_summaries: list[pd.DataFrame] = []
    combined_local_delta_summaries: list[pd.DataFrame] = []
    combined_local_tenor_summaries: list[pd.DataFrame] = []
    objective_to_net_pnl: dict[str, dict[str, np.ndarray]] = {}
    for objective in ("mse", "entropic"):
        bundle = common.load_run_bundle(
            source_run_dir=main_paths.run_dirs[objective],
            device_name=config.device,
        )
        result_batches = {policy_name: [] for policy_name in config.policies}
        component_frames = {policy_name: [] for policy_name in config.policies}
        local_frames: list[pd.DataFrame] = []

        for simulation, hedge_results, decision_indices, maturity_index in _iterate_batches(bundle):
            for policy_name in config.policies:
                result_batches[policy_name].append(hedge_results[policy_name])
                component_frames[policy_name].append(
                    _component_frame(
                        bundle=bundle,
                        policy_name=policy_name,
                        simulation=simulation,
                        hedge_result=hedge_results[policy_name],
                        decision_indices=decision_indices,
                        maturity_index=maturity_index,
                    )
                )
            local_frames.append(
                _local_hedge_error_frame(
                    bundle=bundle,
                    simulation=simulation,
                    hedge_results=hedge_results,
                    decision_indices=decision_indices,
                    maturity_index=maturity_index,
                )
            )

        objective_dir = output_root / objective
        objective_dir.mkdir(parents=True, exist_ok=True)
        summary_rows: list[dict[str, Any]] = []
        objective_to_net_pnl[objective] = {}
        for policy_name in config.policies:
            pooled_result = _concat_hedge_results(result_batches[policy_name])
            component_frame = pd.concat(component_frames[policy_name], ignore_index=True)
            component_frame.to_csv(
                objective_dir / f"{policy_name}_pathwise_components.csv",
                index=False,
            )
            objective_to_net_pnl[objective][policy_name] = component_frame["net_pnl"].to_numpy(
                dtype=float
            )
            summary_rows.append(
                _summary_row(
                    bundle=bundle,
                    policy_name=policy_name,
                    pooled_result=pooled_result,
                    component_frame=component_frame,
                )
            )

        summary_frame = pd.DataFrame(summary_rows)
        summary_frame["objective"] = common.objective_display_name(objective)
        summary_frame.to_csv(objective_dir / "component_summary.csv", index=False)
        summary_frame[
            [
                "policy_name",
                "risk",
                "net_mean_pnl",
                "net_pnl_std",
                "net_pnl_q01",
                "net_pnl_es01",
                "mean_total_cost",
            ]
        ].to_csv(objective_dir / "distribution_summary.csv", index=False)
        combined_summaries.append(summary_frame)

        _plot_mean_components(
            frame=summary_frame,
            objective_label=common.objective_display_name(objective),
            output_path=objective_dir / "mean_component_decomposition.png",
        )
        _plot_gross_vs_net_dispersion(
            frame=summary_frame,
            objective_label=common.objective_display_name(objective),
            output_path=objective_dir / "gross_vs_net_dispersion.png",
        )

        local_frame = pd.concat(local_frames, ignore_index=True)
        local_frame["objective"] = common.objective_display_name(objective)
        delta_labels = _format_interval_labels(config.delta_bucket_edges)
        local_frame["delta_bucket"] = pd.cut(
            local_frame["bs_delta"],
            bins=list(config.delta_bucket_edges),
            labels=delta_labels,
            include_lowest=True,
        )
        tenor_edges = [-np.inf, bundle.run_config.maturity / 3.0, 2.0 * bundle.run_config.maturity / 3.0, np.inf]
        local_frame["tenor_bucket"] = pd.cut(
            local_frame["time_to_maturity"],
            bins=tenor_edges,
            labels=["late", "mid", "early"],
            include_lowest=True,
        )
        local_frame.to_csv(objective_dir / "local_hedge_error_frame.csv", index=False)

        local_delta_summary = _bucket_local_hedge_error_summary(
            frame=local_frame,
            group_columns=["delta_bucket"],
            tail_probability=config.tail_probability,
        )
        local_delta_summary.insert(0, "objective", common.objective_display_name(objective))
        local_delta_summary.to_csv(objective_dir / "local_delta_bucket_summary.csv", index=False)
        combined_local_delta_summaries.append(local_delta_summary)

        local_tenor_summary = _bucket_local_hedge_error_summary(
            frame=local_frame,
            group_columns=["tenor_bucket"],
            tail_probability=config.tail_probability,
        )
        local_tenor_summary.insert(0, "objective", common.objective_display_name(objective))
        local_tenor_summary.to_csv(objective_dir / "local_tenor_bucket_summary.csv", index=False)
        combined_local_tenor_summaries.append(local_tenor_summary)

    combined_summary = pd.concat(combined_summaries, ignore_index=True)
    combined_summary.to_csv(output_root / "combined_component_summary.csv", index=False)
    combined_summary[
        [
            "objective",
            "policy_name",
            "risk",
            "net_mean_pnl",
            "net_pnl_std",
            "net_pnl_q01",
            "net_pnl_es01",
            "mean_total_cost",
        ]
    ].to_csv(output_root / "combined_distribution_summary.csv", index=False)
    _plot_net_pnl_distribution(
        objective_to_net_pnl=objective_to_net_pnl,
        output_path=output_root / "net_pnl_distribution_comparison.png",
    )
    if combined_local_delta_summaries:
        pd.concat(combined_local_delta_summaries, ignore_index=True).to_csv(
            output_root / "combined_local_delta_bucket_summary.csv",
            index=False,
        )
    if combined_local_tenor_summaries:
        pd.concat(combined_local_tenor_summaries, ignore_index=True).to_csv(
            output_root / "combined_local_tenor_bucket_summary.csv",
            index=False,
        )
    print(f"PnL decomposition output dir: {output_root}")
    print()
    print(
        tabulate(
            combined_summary[
                [
                    "objective",
                    "policy_name",
                    "mean_trading_cashflow",
                    "mean_total_cost",
                    "gross_pnl_std",
                    "net_pnl_std",
                    "mean_abs_pre_liquidation_inventory",
                    "max_abs_reconstruction_gap",
                ]
            ].to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
