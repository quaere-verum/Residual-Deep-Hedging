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
from tabulate import tabulate

import contract_generalization_sweep as cgs
import paper_suite_common as common


@dataclass(frozen=True, slots=True)
class FrequencyAblationConfig:
    weekly_suite_dir: str
    python_executable: str
    mse_config_name: str
    entropic_config_name: str
    daily_annual_hedge_frequency: int
    delta_bucket_edges: tuple[float, ...]
    vega_num_buckets: int


def _config_from_hydra(cfg: DictConfig) -> FrequencyAblationConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_delta_edges = resolved.get("delta_bucket_edges", [])
    if not isinstance(raw_delta_edges, list) or len(raw_delta_edges) < 2:
        raise ValueError("delta_bucket_edges must contain at least two values.")
    return FrequencyAblationConfig(
        weekly_suite_dir=str(resolved.get("weekly_suite_dir", "")),
        python_executable=str(resolved.get("python_executable", ".venv/Scripts/python.exe")),
        mse_config_name=str(resolved["mse_config_name"]),
        entropic_config_name=str(resolved["entropic_config_name"]),
        daily_annual_hedge_frequency=int(resolved["daily_annual_hedge_frequency"]),
        delta_bucket_edges=tuple(float(value) for value in raw_delta_edges),
        vega_num_buckets=int(resolved["vega_num_buckets"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _mean_abs_column(path: Path, column: str) -> float:
    frame = pd.read_csv(path / "on_policy_feature_frame.csv")
    return float(frame[column].abs().mean())


def _top_features(path: Path, top_n: int = 3) -> str:
    frame = pd.read_csv(path / "univariate_explanatory_power.csv")
    ordered = frame.sort_values("r2", ascending=False).head(top_n)
    return ", ".join(
        f"{row.feature} ({row.r2:.3f})"
        for row in ordered.itertuples(index=False)
    )


def _summarize_frequency_change(
    *,
    label: str,
    weekly_run_dir: Path,
    daily_run_dir: Path,
    weekly_analysis_dir: Path,
    daily_analysis_dir: Path,
    weekly_implied_dir: Path,
    daily_implied_dir: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    weekly_metrics = common.load_primary_metrics(weekly_run_dir)["results"]
    daily_metrics = common.load_primary_metrics(daily_run_dir)["results"]

    weekly_residual_mag = _mean_abs_column(weekly_analysis_dir, "residual_correction")
    daily_residual_mag = _mean_abs_column(daily_analysis_dir, "residual_correction")
    weekly_implied_mag = _mean_abs_column(weekly_implied_dir, "residual_correction")
    daily_implied_mag = _mean_abs_column(daily_implied_dir, "residual_correction")

    for frequency, metrics, residual_mag, implied_mag, analysis_dir, implied_dir in (
        (
            "weekly",
            weekly_metrics,
            weekly_residual_mag,
            weekly_implied_mag,
            weekly_analysis_dir,
            weekly_implied_dir,
        ),
        (
            "daily",
            daily_metrics,
            daily_residual_mag,
            daily_implied_mag,
            daily_analysis_dir,
            daily_implied_dir,
        ),
    ):
        bs_risk = float(metrics["bs_delta"]["risk"])
        deep_risk = float(metrics["deep"]["risk"])
        residual_risk = float(metrics["residual"]["risk"])
        rows.append(
            {
                "objective": label,
                "frequency": frequency,
                "bs_risk": bs_risk,
                "deep_risk": deep_risk,
                "residual_risk": residual_risk,
                "deep_improvement_vs_bs": bs_risk - deep_risk,
                "residual_improvement_vs_bs": bs_risk - residual_risk,
                "residual_minus_deep_risk": residual_risk - deep_risk,
                "bs_turnover": float(metrics["bs_delta"]["turnover"]),
                "deep_turnover": float(metrics["deep"]["turnover"]),
                "residual_turnover": float(metrics["residual"]["turnover"]),
                "bs_cost": float(metrics["bs_delta"]["mean_transaction_cost"]),
                "deep_cost": float(metrics["deep"]["mean_transaction_cost"]),
                "residual_cost": float(metrics["residual"]["mean_transaction_cost"]),
                "mean_abs_residual_correction": residual_mag,
                "mean_abs_implied_residual": implied_mag,
                "top_residual_features": _top_features(analysis_dir),
                "top_implied_features": _top_features(implied_dir),
            }
        )
    return rows


def _plot_metric_by_frequency(
    *,
    frame: pd.DataFrame,
    value_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    objectives = list(frame["objective"].unique())
    frequencies = list(frame["frequency"].unique())
    x = np.arange(len(objectives), dtype=float)
    width = 0.22

    fig, axis = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for idx, frequency in enumerate(frequencies):
        subset = frame[frame["frequency"] == frequency].set_index("objective").reindex(objectives)
        offset = (idx - (len(frequencies) - 1) / 2.0) * width
        axis.bar(
            x + offset,
            subset[value_column].to_numpy(dtype=float),
            width=width,
            label=frequency.capitalize(),
        )
    axis.set_xticks(x)
    axis.set_xticklabels(objectives)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../conf", config_name="hedging_frequency_ablation")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)

    project_root = Path(__file__).resolve().parents[1]
    weekly_suite_dir = common.resolve_existing_suite_dir(
        config.weekly_suite_dir,
        prefix="paper_result_suite_weekly",
    )
    main_paths = common.load_main_run_paths(weekly_suite_dir)
    python_executable = (
        str((project_root / config.python_executable).resolve())
        if not Path(config.python_executable).is_absolute()
        else config.python_executable
    )

    daily_run_dirs: dict[str, Path] = {}
    daily_analysis_dirs: dict[str, Path] = {}
    daily_implied_dirs: dict[str, Path] = {}

    for objective, config_name in (
        ("mse", config.mse_config_name),
        ("entropic", config.entropic_config_name),
    ):
        weekly_summary = json.loads(
            (main_paths.run_dirs[objective] / "summary.json").read_text(encoding="utf-8")
        )
        weekly_config = weekly_summary["config"]
        run_dir = common.run_experiment_command(
            project_root=project_root,
            python_executable=python_executable,
            config_name=config_name,
            run_dir=output_root / "daily_runs" / objective,
            overrides=[
                f"annual_hedge_frequency={config.daily_annual_hedge_frequency}",
                f"mlflow_experiment_name=main_frequency_ablation_{objective}_daily",
                f"mlflow_run_name={objective}_daily_{config.daily_annual_hedge_frequency}",
                f"seed={weekly_config['seed']}",
                f"strike={weekly_config['strike']}",
                f"maturity={weekly_config['maturity']}",
                f"hidden_sizes=[{','.join(str(size) for size in weekly_config['hidden_sizes'])}]",
                f"transaction_cost_rate={weekly_config['transaction_cost_rate']}",
                f"bs_observation_mode={weekly_config['bs_observation_mode']}",
            ],
        )
        daily_run_dirs[objective] = run_dir
        daily_analysis_dirs[objective] = common.ensure_residual_mapping_analysis(
            project_root=project_root,
            python_executable=python_executable,
            source_run_dir=run_dir,
            output_dir=output_root / "analysis" / "explicit" / objective,
        )
        daily_implied_dirs[objective] = common.ensure_implied_residual_mapping_analysis(
            project_root=project_root,
            python_executable=python_executable,
            source_run_dir=run_dir,
            output_dir=output_root / "analysis" / "implied" / objective,
        )

        cgs._create_objective_comparison_bundle(
            output_dir=output_root / "comparison" / "explicit" / objective,
            left_analysis_dir=main_paths.analysis_dirs[objective],
            right_analysis_dir=daily_analysis_dirs[objective],
            left_label="Weekly",
            right_label="Daily",
        )
        cgs._create_practitioner_bundle(
            output_dir=output_root / "comparison" / "explicit_practitioner" / objective,
            left_analysis_dir=main_paths.analysis_dirs[objective],
            right_analysis_dir=daily_analysis_dirs[objective],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
            left_label="Weekly",
            right_label="Daily",
        )
        cgs._create_objective_comparison_bundle(
            output_dir=output_root / "comparison" / "implied" / objective,
            left_analysis_dir=main_paths.implied_analysis_dirs[objective],
            right_analysis_dir=daily_implied_dirs[objective],
            left_label="Weekly",
            right_label="Daily",
        )
        cgs._create_practitioner_bundle(
            output_dir=output_root / "comparison" / "implied_practitioner" / objective,
            left_analysis_dir=main_paths.implied_analysis_dirs[objective],
            right_analysis_dir=daily_implied_dirs[objective],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
            left_label="Weekly",
            right_label="Daily",
        )

    summary_rows: list[dict[str, Any]] = []
    for objective in ("mse", "entropic"):
        summary_rows.extend(
            _summarize_frequency_change(
                label=common.objective_display_name(objective),
                weekly_run_dir=main_paths.run_dirs[objective],
                daily_run_dir=daily_run_dirs[objective],
                weekly_analysis_dir=main_paths.analysis_dirs[objective],
                daily_analysis_dir=daily_analysis_dirs[objective],
                weekly_implied_dir=main_paths.implied_analysis_dirs[objective],
                daily_implied_dir=daily_implied_dirs[objective],
            )
        )

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_root / "frequency_ablation_summary.csv", index=False)

    _plot_metric_by_frequency(
        frame=summary_frame,
        value_column="mean_abs_residual_correction",
        ylabel="Mean abs. residual correction",
        title="Residual magnitude by hedging frequency",
        output_path=output_root / "residual_magnitude_by_frequency.png",
    )
    _plot_metric_by_frequency(
        frame=summary_frame,
        value_column="residual_minus_deep_risk",
        ylabel="Residual risk - deep risk",
        title="Residual vs deep risk gap by hedging frequency",
        output_path=output_root / "residual_vs_deep_gap_by_frequency.png",
    )
    _plot_metric_by_frequency(
        frame=summary_frame,
        value_column="residual_turnover",
        ylabel="Residual turnover",
        title="Residual turnover by hedging frequency",
        output_path=output_root / "residual_turnover_by_frequency.png",
    )

    payload = {
        "weekly_suite_dir": str(weekly_suite_dir),
        "daily_run_dirs": {objective: str(path) for objective, path in daily_run_dirs.items()},
        "daily_analysis_dirs": {objective: str(path) for objective, path in daily_analysis_dirs.items()},
        "daily_implied_analysis_dirs": {
            objective: str(path) for objective, path in daily_implied_dirs.items()
        },
    }
    (output_root / "frequency_ablation_manifest.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    display_columns = [
        "objective",
        "frequency",
        "bs_risk",
        "deep_risk",
        "residual_risk",
        "residual_minus_deep_risk",
        "residual_turnover",
        "mean_abs_residual_correction",
        "mean_abs_implied_residual",
    ]
    print(f"Frequency ablation output dir: {output_root}")
    print()
    print(
        tabulate(
            summary_frame[display_columns].to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
