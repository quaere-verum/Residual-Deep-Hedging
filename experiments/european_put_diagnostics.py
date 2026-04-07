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
    from european_put_mvp import (
        ExperimentConfig,
        _concat_hedge_results,
        _make_black_scholes_pricer,
        _make_control_grid,
        _make_deep_policy,
        _make_feature_builder,
        _make_market_pricer,
        _make_model,
        _make_risk_measure,
        _make_state_enricher,
        _resolve_device,
    )
except ModuleNotFoundError:
    from experiments.european_put_mvp import (
        ExperimentConfig,
        _concat_hedge_results,
        _make_black_scholes_pricer,
        _make_control_grid,
        _make_deep_policy,
        _make_feature_builder,
        _make_market_pricer,
        _make_model,
        _make_risk_measure,
        _make_state_enricher,
        _resolve_device,
    )
from reshedge import (
    BSDeltaPolicy,
    ConstantHedgePolicy,
    DeepPolicy,
    EuropeanPut,
    HedgingEngine,
    ResidualPolicy,
)
from reshedge.evaluation.metrics import summarize_hedge_result
from reshedge.execution.hedge_result import HedgeResult
from reshedge.risk.base import RiskMeasure
from reshedge.simulation.simulation_state import SimulationState


@dataclass(frozen=True, slots=True)
class DiagnosticsConfig:
    source_run_dir: str
    device: str
    diagnostic_num_batches: int
    diagnostic_batch_size: int
    diagnostic_seed_offset: int
    surface_spot_min_mult: float
    surface_spot_max_mult: float
    surface_spot_points: int
    surface_inventory: float
    surface_num_time_slices: int


def _config_from_hydra(cfg: DictConfig) -> DiagnosticsConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return DiagnosticsConfig(
        source_run_dir=str(resolved.get("source_run_dir", "")),
        device=str(resolved["device"]),
        diagnostic_num_batches=int(resolved["diagnostic_num_batches"]),
        diagnostic_batch_size=int(resolved["diagnostic_batch_size"]),
        diagnostic_seed_offset=int(resolved["diagnostic_seed_offset"]),
        surface_spot_min_mult=float(resolved["surface_spot_min_mult"]),
        surface_spot_max_mult=float(resolved["surface_spot_max_mult"]),
        surface_spot_points=int(resolved["surface_spot_points"]),
        surface_inventory=float(resolved["surface_inventory"]),
        surface_num_time_slices=int(resolved["surface_num_time_slices"]),
    )


def _resolve_source_run_dir(raw: str) -> Path:
    if raw:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"source_run_dir does not exist: {path}")
        return path

    candidates = sorted(
        Path("outputs").glob("full_european_put_mvp/*/*"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            "source_run_dir was not provided and no outputs/full_european_put_mvp/*/* runs exist."
        )
    return candidates[-1].resolve()


def _load_source_summary(source_run_dir: Path) -> tuple[ExperimentConfig, float, dict[str, Any]]:
    summary_path = source_run_dir / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    config_payload = dict(payload["config"])
    config_payload.setdefault("post_pretraining_scheduler_warmup_iterations", 0)
    config_payload.setdefault("post_pretraining_checkpoint_warmup_iterations", 0)
    config_payload.setdefault("post_pretraining_reload_best_checkpoint_on_lr_drop", True)
    config = ExperimentConfig(**config_payload)
    initial_cash = float(payload["initial_cash"])
    return config, initial_cash, payload


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _load_checkpoint(path: Path, *, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def _load_policy_suite(
    *,
    source_run_dir: Path,
    run_config: ExperimentConfig,
    initial_cash: float,
    device: torch.device,
) -> tuple[dict[str, HedgingEngine], Any, DeepPolicy, ResidualPolicy]:
    market_pricer = _make_market_pricer(run_config, device)
    black_scholes_pricer = _make_black_scholes_pricer(run_config, device)
    diagnostic_enricher = _make_state_enricher(
        run_config,
        black_scholes_pricer=black_scholes_pricer,
        market_pricer=market_pricer,
        required_observables=("implied_vol", "price", "delta", "gamma", "vega"),
    )

    deep_feature_builder = _make_feature_builder(
        run_config,
        device=device,
        volatility_feature=run_config.deep_volatility_feature,
        include_time_to_maturity=(run_config.deep_policy_architecture != "time_indexed"),
        include_inventory=run_config.deep_include_inventory,
        include_implied_vol_feature=run_config.deep_include_implied_vol_feature,
    )
    control_grid = _make_control_grid(run_config, device)
    deep_policy = _make_deep_policy(
        run_config,
        feature_builder=deep_feature_builder,
        control_grid=control_grid,
        device=device,
    )
    deep_checkpoint = _load_checkpoint(
        source_run_dir / "checkpoints" / "deep.pt",
        device=device,
    )
    deep_policy.load_state_dict(deep_checkpoint["state_dict"])
    deep_policy.eval()

    residual_feature_builder = _make_feature_builder(
        run_config,
        device=device,
        volatility_feature=run_config.residual_volatility_feature,
        include_inventory=run_config.residual_include_inventory,
        include_implied_vol_feature=run_config.residual_include_implied_vol_feature,
    )
    residual_policy = ResidualPolicy(
        benchmark_policy=BSDeltaPolicy().to(device),
        feature_builder=residual_feature_builder,
        hidden_sizes=run_config.hidden_sizes,
        zero_init_output=True,
    ).to(device)
    residual_checkpoint = _load_checkpoint(
        source_run_dir / "checkpoints" / "residual.pt",
        device=device,
    )
    residual_policy.load_state_dict(residual_checkpoint["state_dict"])
    residual_policy.eval()

    def _make_engine(policy: torch.nn.Module, *, enrich: bool) -> HedgingEngine:
        return HedgingEngine(
            product=EuropeanPut(
                maturity=run_config.maturity,
                strike=run_config.strike,
            ).to(device),
            policy=policy,
            initial_cash=initial_cash,
            transaction_cost_rate=run_config.transaction_cost_rate,
            max_abs_position=run_config.max_abs_position,
            state_enricher=diagnostic_enricher if enrich else None,
        )

    engines = {
        "no_hedge": _make_engine(ConstantHedgePolicy(0.0).to(device), enrich=False),
        "bs_delta": _make_engine(BSDeltaPolicy().to(device), enrich=True),
        "deep": _make_engine(deep_policy, enrich=True),
        "residual": _make_engine(residual_policy, enrich=True),
    }
    return engines, diagnostic_enricher, deep_policy, residual_policy


def _collect_pooled_results(
    *,
    run_config: ExperimentConfig,
    diagnostics_config: DiagnosticsConfig,
    control_grid,
    engines: dict[str, HedgingEngine],
    device: torch.device,
) -> tuple[dict[str, HedgeResult], torch.Tensor]:
    product = EuropeanPut(maturity=run_config.maturity, strike=run_config.strike).to(device)
    master_grid = control_grid.merge(product.get_timegrid())
    decision_indices = master_grid.find_times_in_grid(control_grid.time_grid)

    hedge_result_batches: dict[str, list[HedgeResult]] = {name: [] for name in engines}
    variance_batches: list[torch.Tensor] = []

    for engine in engines.values():
        engine.bind(control_grid)
        engine.policy.eval()

    for batch_idx in range(diagnostics_config.diagnostic_num_batches):
        seed = run_config.seed + diagnostics_config.diagnostic_seed_offset + batch_idx
        model = _make_model(run_config, device)
        model.bind(master_grid)
        generator = torch.Generator(device=device.type).manual_seed(seed)
        simulation = model.simulate(
            batch_size=diagnostics_config.diagnostic_batch_size,
            generator=generator,
        )
        if simulation.variance is None:
            raise RuntimeError("simulation.variance is required for diagnostics.")

        variance_batches.append(
            simulation.variance[:, decision_indices].detach().cpu(),
        )
        for policy_name, engine in engines.items():
            with torch.no_grad():
                hedge_result_batches[policy_name].append(engine.run(simulation))

    pooled_results = {
        name: _concat_hedge_results(results)
        for name, results in hedge_result_batches.items()
    }
    representative_variances = torch.cat(variance_batches, dim=0).median(dim=0).values.to(
        device=device,
        dtype=torch.float32,
    )
    return pooled_results, representative_variances


def _tail_mean(values: torch.Tensor, quantile: float) -> float:
    cutoff = torch.quantile(values, quantile)
    tail = values[values <= cutoff]
    return float(tail.mean().item())


def _policy_metrics_table(
    *,
    pooled_results: dict[str, HedgeResult],
    risk_measure: RiskMeasure,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for policy_name, hedge_result in pooled_results.items():
        metrics = summarize_hedge_result(
            policy_name=policy_name,
            hedge_result=hedge_result,
            risk_measure=risk_measure,
        ).to_dict()
        pnl = hedge_result.pnl.detach().cpu()
        rows.append(
            {
                **metrics,
                "pnl_q01": float(torch.quantile(pnl, 0.01).item()),
                "pnl_q05": float(torch.quantile(pnl, 0.05).item()),
                "pnl_es01": _tail_mean(pnl, 0.01),
                "pnl_es05": _tail_mean(pnl, 0.05),
            }
        )
    return pd.DataFrame(rows)


def _build_inventory_zero_surface(
    *,
    run_config: ExperimentConfig,
    control_grid,
    representative_variances: torch.Tensor,
    deep_policy: DeepPolicy,
    residual_policy: ResidualPolicy,
    state_enricher,
    diagnostics_config: DiagnosticsConfig,
    device: torch.device,
) -> pd.DataFrame:
    spot_grid = torch.linspace(
        diagnostics_config.surface_spot_min_mult * run_config.strike,
        diagnostics_config.surface_spot_max_mult * run_config.strike,
        diagnostics_config.surface_spot_points,
        device=device,
        dtype=torch.float32,
    )
    zero_inventory = torch.full_like(spot_grid, diagnostics_config.surface_inventory)
    control_times = control_grid.time_grid

    frames: list[pd.DataFrame] = []
    with torch.no_grad():
        for time_idx, time_value in enumerate(control_times):
            t = float(time_value.item())
            t_prev = float(control_times[time_idx - 1].item()) if time_idx > 0 else t
            t_next = (
                float(control_times[time_idx + 1].item())
                if time_idx + 1 < control_times.numel()
                else run_config.maturity
            )
            variance = representative_variances[time_idx].expand_as(spot_grid)
            state = SimulationState(
                spot=spot_grid,
                spot_previous=spot_grid,
                variance=variance,
                inventory=zero_inventory,
                log_return=torch.zeros_like(spot_grid),
                t_prev=t_prev,
                t=t,
                t_next=t_next,
            )
            maybe_state = state_enricher(state)
            if maybe_state is not None:
                state = maybe_state

            if (
                state.bs_delta is None
                or state.bs_gamma is None
                or state.bs_vega is None
                or state.bs_implied_vol is None
            ):
                raise RuntimeError("Diagnostic state enrichment did not populate BS observables.")

            bs_delta = state.bs_delta
            deep_delta = deep_policy(state)
            residual_delta = residual_policy(state)
            tau = float(run_config.maturity - t)

            frame = pd.DataFrame(
                {
                    "t": np.full(spot_grid.numel(), t, dtype=float),
                    "time_to_maturity": np.full(spot_grid.numel(), tau, dtype=float),
                    "spot": spot_grid.detach().cpu().numpy(),
                    "log_moneyness": torch.log(spot_grid / run_config.strike)
                    .detach()
                    .cpu()
                    .numpy(),
                    "variance": variance.detach().cpu().numpy(),
                    "implied_vol": state.bs_implied_vol.detach().cpu().numpy(),
                    "bs_delta": bs_delta.detach().cpu().numpy(),
                    "bs_gamma": state.bs_gamma.detach().cpu().numpy(),
                    "bs_vega": state.bs_vega.detach().cpu().numpy(),
                    "deep_delta": deep_delta.detach().cpu().numpy(),
                    "residual_delta": residual_delta.detach().cpu().numpy(),
                }
            )
            frame["deep_correction"] = frame["deep_delta"] - frame["bs_delta"]
            frame["residual_correction"] = frame["residual_delta"] - frame["bs_delta"]
            frame["residual_minus_deep"] = frame["residual_delta"] - frame["deep_delta"]
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _surface_summary_table(surface_frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        surface_frame.groupby(["t", "time_to_maturity"], as_index=False)
        .agg(
            representative_vol=("implied_vol", "median"),
            mean_abs_deep_correction=("deep_correction", lambda s: float(np.mean(np.abs(s)))),
            mean_abs_residual_correction=(
                "residual_correction",
                lambda s: float(np.mean(np.abs(s))),
            ),
            mean_abs_residual_vs_deep=(
                "residual_minus_deep",
                lambda s: float(np.mean(np.abs(s))),
            ),
            max_abs_residual_vs_deep=(
                "residual_minus_deep",
                lambda s: float(np.max(np.abs(s))),
            ),
        )
        .sort_values("t")
        .reset_index(drop=True)
    )
    return summary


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
    responses: list[str],
    predictors: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for response in responses:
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
            correlation = 0.0 if np.std(x) < 1e-12 or np.std(y) < 1e-12 else float(np.corrcoef(x, y)[0, 1])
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
    responses: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_specs = {
        "local": ["log_moneyness", "time_to_maturity"],
        "greeks": ["implied_vol", "bs_delta", "bs_gamma", "bs_vega"],
        "combined": [
            "log_moneyness",
            "time_to_maturity",
            "implied_vol",
            "bs_delta",
            "bs_gamma",
            "bs_vega",
        ],
    }
    summary_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    for response in responses:
        for model_name, predictors in model_specs.items():
            summary_row, coefficient_block = _fit_linear_model(
                frame,
                response=response,
                predictors=predictors,
            )
            summary_row["model_family"] = model_name
            summary_rows.append(summary_row)
            for row in coefficient_block:
                row["model_family"] = model_name
            coefficient_rows.extend(coefficient_block)
    return pd.DataFrame(summary_rows), pd.DataFrame(coefficient_rows)


def _select_time_slice_values(control_grid, num_slices: int) -> list[float]:
    unique_indices = sorted(
        set(np.linspace(0, control_grid.num_times() - 1, num=max(num_slices, 1), dtype=int))
    )
    return [float(control_grid.time_grid[idx].item()) for idx in unique_indices]


def _plot_delta_slices(
    *,
    surface_frame: pd.DataFrame,
    slice_times: list[float],
    output_path: Path,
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
        axis.plot(subset["spot"], subset["bs_delta"], label="BS delta", linewidth=2.0)
        axis.plot(subset["spot"], subset["deep_delta"], label="Deep hedge", linewidth=2.0)
        axis.plot(subset["spot"], subset["residual_delta"], label="Residual hedge", linewidth=2.0)
        tau = float(subset["time_to_maturity"].iloc[0])
        axis.set_title(f"t={time_value:.2f}, tau={tau:.2f}")
        axis.set_xlabel("Spot")
        axis.set_ylabel("Target inventory")
        axis.grid(alpha=0.25)
    for axis in axes_array[len(slice_times):]:
        axis.axis("off")
    handles, labels = axes_array[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_correction_heatmaps(
    *,
    surface_frame: pd.DataFrame,
    output_path: Path,
) -> None:
    pivot_index = "time_to_maturity"
    pivot_columns = "log_moneyness"
    residual_grid = surface_frame.pivot(
        index=pivot_index,
        columns=pivot_columns,
        values="residual_correction",
    ).sort_index()
    deep_grid = surface_frame.pivot(
        index=pivot_index,
        columns=pivot_columns,
        values="deep_correction",
    ).sort_index()
    gap_grid = surface_frame.assign(
        abs_gap=np.abs(surface_frame["residual_minus_deep"]),
    ).pivot(index=pivot_index, columns=pivot_columns, values="abs_gap").sort_index()

    vmax = max(
        float(np.abs(residual_grid.to_numpy()).max()),
        float(np.abs(deep_grid.to_numpy()).max()),
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    heatmaps = [
        ("Residual correction", residual_grid, "coolwarm", -vmax, vmax),
        ("Deep correction", deep_grid, "coolwarm", -vmax, vmax),
        ("|Residual - Deep|", gap_grid, "viridis", 0.0, float(gap_grid.to_numpy().max())),
    ]
    for axis, (title, grid, cmap, vmin, vmax_local) in zip(axes, heatmaps):
        image = axis.imshow(
            grid.to_numpy(),
            aspect="auto",
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax_local,
        )
        axis.set_title(title)
        axis.set_xlabel("Log-moneyness")
        axis.set_ylabel("Time to maturity")
        x_positions = np.linspace(0, grid.shape[1] - 1, num=min(5, grid.shape[1]), dtype=int)
        y_positions = np.linspace(0, grid.shape[0] - 1, num=min(5, grid.shape[0]), dtype=int)
        axis.set_xticks(x_positions)
        axis.set_xticklabels([f"{grid.columns[idx]:.2f}" for idx in x_positions])
        axis.set_yticks(y_positions)
        axis.set_yticklabels([f"{grid.index[idx]:.2f}" for idx in y_positions])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_pnl_ecdf(
    *,
    pooled_results: dict[str, HedgeResult],
    output_path: Path,
) -> None:
    policies = ["bs_delta", "deep", "residual"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    all_pnls = np.concatenate(
        [pooled_results[name].pnl.detach().cpu().numpy() for name in policies],
    )
    left_tail_cutoff = float(np.quantile(all_pnls, 0.2))

    for policy_name in policies:
        pnl = np.sort(pooled_results[policy_name].pnl.detach().cpu().numpy())
        ecdf = np.arange(1, pnl.size + 1, dtype=float) / pnl.size
        label = {
            "bs_delta": "BS delta",
            "deep": "Deep hedge",
            "residual": "Residual hedge",
        }[policy_name]
        axes[0].plot(pnl, ecdf, linewidth=2.0, label=label)
        axes[1].plot(pnl, ecdf, linewidth=2.0, label=label)

    axes[0].set_title("PnL ECDF")
    axes[1].set_title("PnL ECDF (left-tail zoom)")
    axes[0].set_xlabel("PnL")
    axes[1].set_xlabel("PnL")
    axes[0].set_ylabel("Empirical CDF")
    axes[1].set_ylabel("Empirical CDF")
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    axes[1].set_xlim(all_pnls.min(), left_tail_cutoff)
    axes[0].legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_summary_json(
    *,
    output_path: Path,
    source_run_dir: Path,
    policy_metrics: pd.DataFrame,
    surface_summary: pd.DataFrame,
    multivariate_summary: pd.DataFrame,
) -> None:
    payload = {
        "source_run_dir": str(source_run_dir),
        "policy_metrics": policy_metrics.to_dict(orient="records"),
        "surface_summary": surface_summary.to_dict(orient="records"),
        "multivariate_explanatory_power": multivariate_summary.to_dict(orient="records"),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(version_base="1.3", config_path="../conf", config_name="european_put_diagnostics")
def main(cfg: DictConfig) -> None:
    diagnostics_config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    source_run_dir = _resolve_source_run_dir(diagnostics_config.source_run_dir)
    run_config, initial_cash, source_summary = _load_source_summary(source_run_dir)
    device = _resolve_device(diagnostics_config.device if diagnostics_config.device != "source" else run_config.device)

    control_grid = _make_control_grid(run_config, device)
    risk_measure = _make_risk_measure(run_config, device=device)

    engines, state_enricher, deep_policy, residual_policy = _load_policy_suite(
        source_run_dir=source_run_dir,
        run_config=run_config,
        initial_cash=initial_cash,
        device=device,
    )

    pooled_results, representative_variances = _collect_pooled_results(
        run_config=run_config,
        diagnostics_config=diagnostics_config,
        control_grid=control_grid,
        engines=engines,
        device=device,
    )
    policy_metrics = _policy_metrics_table(
        pooled_results=pooled_results,
        risk_measure=risk_measure,
    ).sort_values("policy_name")
    policy_metrics.to_csv(output_dir / "policy_metrics.csv", index=False)

    surface_frame = _build_inventory_zero_surface(
        run_config=run_config,
        control_grid=control_grid,
        representative_variances=representative_variances,
        deep_policy=deep_policy,
        residual_policy=residual_policy,
        state_enricher=state_enricher,
        diagnostics_config=diagnostics_config,
        device=device,
    )
    surface_frame.to_csv(output_dir / "inventory0_surface.csv", index=False)

    surface_summary = _surface_summary_table(surface_frame)
    surface_summary.to_csv(output_dir / "surface_time_slice_summary.csv", index=False)

    univariate_summary = _univariate_explanatory_power(
        surface_frame,
        responses=["deep_correction", "residual_correction"],
        predictors=[
            "log_moneyness",
            "time_to_maturity",
            "implied_vol",
            "bs_delta",
            "bs_gamma",
            "bs_vega",
        ],
    ).sort_values(["response", "r2"], ascending=[True, False])
    univariate_summary.to_csv(output_dir / "univariate_explanatory_power.csv", index=False)

    multivariate_summary, coefficient_summary = _multivariate_explanatory_power(
        surface_frame,
        responses=["deep_correction", "residual_correction"],
    )
    multivariate_summary.sort_values(["response", "r2"], ascending=[True, False]).to_csv(
        output_dir / "multivariate_explanatory_power.csv",
        index=False,
    )
    coefficient_summary.to_csv(output_dir / "multivariate_coefficients.csv", index=False)

    slice_times = _select_time_slice_values(
        control_grid,
        diagnostics_config.surface_num_time_slices,
    )
    _plot_delta_slices(
        surface_frame=surface_frame,
        slice_times=slice_times,
        output_path=output_dir / "delta_slices_inventory0.png",
    )
    _plot_correction_heatmaps(
        surface_frame=surface_frame,
        output_path=output_dir / "correction_heatmaps_inventory0.png",
    )
    _plot_pnl_ecdf(
        pooled_results=pooled_results,
        output_path=output_dir / "pnl_ecdf.png",
    )

    _write_summary_json(
        output_path=output_dir / "diagnostic_summary.json",
        source_run_dir=source_run_dir,
        policy_metrics=policy_metrics,
        surface_summary=surface_summary,
        multivariate_summary=multivariate_summary,
    )

    table = policy_metrics[
        [
            "policy_name",
            "risk",
            "mean_pnl",
            "pnl_std",
            "pnl_q01",
            "pnl_es01",
            "turnover",
        ]
    ]
    print(tabulate(table.to_dict(orient="records"), headers="keys", floatfmt=".6f"))
    print()
    print(
        tabulate(
            multivariate_summary.sort_values(
                ["response", "r2"],
                ascending=[True, False],
            ).to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )
    print(f"Source run dir: {source_run_dir}")
    print(f"Diagnostics output dir: {output_dir}")
    print(f"Source run summary metrics file: {source_run_dir / 'summary.json'}")
    print(f"Source run metadata keys: {list(source_summary.keys())}")


if __name__ == "__main__":
    main()
