from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from tabulate import tabulate

import residual_mapping_comparison as comparison
import residual_mapping_practitioner_comparison as practitioner


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    label: str
    strike: float
    maturity: float
    existing_run_dirs: dict[str, str] | None = None
    existing_analysis_dirs: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class ContractGeneralizationConfig:
    python_executable: str
    mse_config_name: str
    entropic_config_name: str
    baseline: ScenarioSpec
    contracts: tuple[ScenarioSpec, ...]
    delta_bucket_edges: tuple[float, ...]
    vega_num_buckets: int


def _config_from_hydra(cfg: DictConfig) -> ContractGeneralizationConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)

    def parse_scenario(raw: dict[str, Any]) -> ScenarioSpec:
        existing_run_dirs = raw.get("existing_run_dirs")
        existing_analysis_dirs = raw.get("existing_analysis_dirs")
        return ScenarioSpec(
            label=str(raw["label"]),
            strike=float(raw["strike"]),
            maturity=float(raw["maturity"]),
            existing_run_dirs=(
                {str(key): str(value) for key, value in existing_run_dirs.items()}
                if isinstance(existing_run_dirs, dict)
                else None
            ),
            existing_analysis_dirs=(
                {str(key): str(value) for key, value in existing_analysis_dirs.items()}
                if isinstance(existing_analysis_dirs, dict)
                else None
            ),
        )

    raw_contracts = resolved.get("contracts", [])
    if not isinstance(raw_contracts, list):
        raise ValueError("contracts must be a list.")
    raw_delta_edges = resolved.get("delta_bucket_edges", [])
    if not isinstance(raw_delta_edges, list) or len(raw_delta_edges) < 2:
        raise ValueError("delta_bucket_edges must contain at least two values.")

    return ContractGeneralizationConfig(
        python_executable=str(resolved.get("python_executable", "python")),
        mse_config_name=str(resolved["mse_config_name"]),
        entropic_config_name=str(resolved["entropic_config_name"]),
        baseline=parse_scenario(dict(resolved["baseline"])),
        contracts=tuple(parse_scenario(dict(item)) for item in raw_contracts),
        delta_bucket_edges=tuple(float(value) for value in raw_delta_edges),
        vega_num_buckets=int(resolved["vega_num_buckets"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _resolve_path(project_root: Path, raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _ensure_exists(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{description} does not exist: {path}")
    return path


def _run_command(*, command: list[str], cwd: Path) -> None:
    print()
    print("Running command:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(cwd), check=True)


def _ensure_experiment_run(
    *,
    project_root: Path,
    python_executable: str,
    config_name: str,
    scenario: ScenarioSpec,
    objective: str,
    run_dir: Path,
) -> Path:
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"Reusing existing {objective} run for {scenario.label}: {run_dir}")
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    mlflow_experiment_name = f"contract_generalization_{objective}"
    mlflow_run_name = scenario.label
    command = [
        python_executable,
        str(project_root / "experiments" / "european_put_mvp.py"),
        "--config-name",
        config_name,
        f"hydra.run.dir={run_dir.as_posix()}",
        f"strike={scenario.strike}",
        f"maturity={scenario.maturity}",
        f"mlflow_experiment_name={mlflow_experiment_name}",
        f"mlflow_run_name={mlflow_run_name}",
    ]
    _run_command(command=command, cwd=project_root)
    return _ensure_exists(summary_path, "Experiment summary").parent


def _ensure_residual_mapping_analysis(
    *,
    project_root: Path,
    python_executable: str,
    source_run_dir: Path,
    analysis_dir: Path,
) -> Path:
    summary_path = analysis_dir / "analysis_summary.json"
    if summary_path.exists():
        print(f"Reusing existing residual mapping analysis: {analysis_dir}")
        return analysis_dir

    analysis_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python_executable,
        str(project_root / "experiments" / "residual_mapping_analysis.py"),
        f"hydra.run.dir={analysis_dir.as_posix()}",
        f"source_run_dir={source_run_dir.as_posix()}",
    ]
    _run_command(command=command, cwd=project_root)
    return _ensure_exists(summary_path, "Analysis summary").parent


def _create_objective_comparison_bundle(
    *,
    output_dir: Path,
    left_analysis_dir: Path,
    right_analysis_dir: Path,
    left_label: str = "MSE",
    right_label: str = "Entropic",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    bundles = [
        comparison._load_bundle(left_analysis_dir, left_label),
        comparison._load_bundle(right_analysis_dir, right_label),
    ]
    common_features = comparison._common_features(bundles)
    univariate = comparison._combine_table(bundles, key="univariate")
    multivariate = comparison._combine_table(bundles, key="multivariate")
    profiles = comparison._combine_table(bundles, key="profiles")
    consistency = pd.DataFrame(
        [{"objective": bundle["label"], **bundle["summary"]["consistency_summary"]} for bundle in bundles]
    )
    region_summary = pd.concat(
        [comparison._zero_inventory_region_summary(bundle) for bundle in bundles],
        ignore_index=True,
    )

    univariate.to_csv(output_dir / "univariate_comparison.csv", index=False)
    multivariate.to_csv(output_dir / "multivariate_comparison.csv", index=False)
    profiles.to_csv(output_dir / "feature_profile_comparison.csv", index=False)
    consistency.to_csv(output_dir / "consistency_comparison.csv", index=False)
    region_summary.to_csv(output_dir / "zero_inventory_region_summary.csv", index=False)

    comparison._plot_feature_r2_comparison(
        frame=univariate,
        features=common_features,
        output_path=output_dir / "feature_r2_comparison.png",
    )
    comparison._plot_multivariate_r2_comparison(
        frame=multivariate,
        output_path=output_dir / "multivariate_r2_comparison.png",
    )
    comparison._plot_feature_profile_comparison(
        frame=profiles,
        features=common_features,
        output_path=output_dir / "feature_profile_comparison.png",
    )
    comparison._plot_zero_inventory_heatmap_comparison(
        bundles=bundles,
        surface_key="surface",
        output_path=output_dir / "zero_inventory_heatmap_comparison.png",
        title_prefix="inventory = 0",
    )
    comparison._plot_zero_inventory_slice_comparison(
        bundles=bundles,
        surface_key="surface",
        num_slices=4,
        output_path=output_dir / "zero_inventory_slice_comparison.png",
    )
    comparison._plot_zero_inventory_heatmap_comparison(
        bundles=bundles,
        surface_key="on_policy_surface",
        output_path=output_dir / "on_policy_inventory_heatmap_comparison.png",
        title_prefix="representative on-policy inventory",
    )
    comparison._plot_zero_inventory_slice_comparison(
        bundles=bundles,
        surface_key="on_policy_surface",
        num_slices=4,
        output_path=output_dir / "on_policy_inventory_slice_comparison.png",
    )
    comparison._plot_inventory_slice_comparison(
        bundles=bundles,
        output_path=output_dir / "inventory_slice_comparison.png",
    )
    comparison._write_summary_json(
        output_path=output_dir / "comparison_summary.json",
        bundles=bundles,
        common_features=common_features,
    )
    return output_dir


def _create_practitioner_bundle(
    *,
    output_dir: Path,
    left_analysis_dir: Path,
    right_analysis_dir: Path,
    delta_bucket_edges: tuple[float, ...],
    vega_num_buckets: int,
    left_label: str = "MSE",
    right_label: str = "Entropic",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    bundles = [
        practitioner._load_bundle(left_analysis_dir, left_label),
        practitioner._load_bundle(right_analysis_dir, right_label),
    ]
    delta_labels, vega_labels = practitioner._assign_common_buckets(
        bundles=bundles,
        delta_edges=delta_bucket_edges,
        vega_num_buckets=vega_num_buckets,
    )
    combined = pd.concat([bundle["frame"] for bundle in bundles], ignore_index=True)

    delta_bucket_summary = practitioner._bucket_summary(combined, group_columns=["label", "delta_bucket"])
    vega_bucket_summary = practitioner._bucket_summary(combined, group_columns=["label", "vega_bucket"])
    tenor_bucket_summary = practitioner._bucket_summary(combined, group_columns=["label", "tenor_bucket"])
    delta_tenor_summary = practitioner._bucket_summary(
        combined,
        group_columns=["label", "tenor_bucket", "delta_bucket"],
    )
    vega_tenor_summary = practitioner._bucket_summary(
        combined,
        group_columns=["label", "tenor_bucket", "vega_bucket"],
    )

    delta_bucket_summary.to_csv(output_dir / "delta_bucket_summary.csv", index=False)
    vega_bucket_summary.to_csv(output_dir / "vega_bucket_summary.csv", index=False)
    tenor_bucket_summary.to_csv(output_dir / "tenor_bucket_summary.csv", index=False)
    delta_tenor_summary.to_csv(output_dir / "delta_tenor_summary.csv", index=False)
    vega_tenor_summary.to_csv(output_dir / "vega_tenor_summary.csv", index=False)

    practitioner._plot_bucket_lines(
        frame=delta_bucket_summary,
        bucket_column="delta_bucket",
        x_column="mean_bs_delta",
        xlabel="Mean BS delta in bucket",
        title="Residual correction by BS-delta bucket",
        output_path=output_dir / "delta_bucket_comparison.png",
    )
    practitioner._plot_bucket_lines(
        frame=vega_bucket_summary,
        bucket_column="vega_bucket",
        x_column="mean_bs_vega",
        xlabel="Mean BS vega in bucket",
        title="Residual correction by BS-vega bucket",
        output_path=output_dir / "vega_bucket_comparison.png",
    )
    practitioner._plot_bucket_heatmaps(
        frame=delta_tenor_summary,
        bucket_column="delta_bucket",
        bucket_order=delta_labels,
        output_path=output_dir / "delta_tenor_heatmap_comparison.png",
        title="delta bucket x tenor bucket",
    )
    practitioner._plot_bucket_heatmaps(
        frame=vega_tenor_summary,
        bucket_column="vega_bucket",
        bucket_order=vega_labels,
        output_path=output_dir / "vega_tenor_heatmap_comparison.png",
        title="vega bucket x tenor bucket",
    )
    practitioner._write_summary_json(
        output_path=output_dir / "practitioner_summary.json",
        delta_summary=delta_bucket_summary,
        vega_summary=vega_bucket_summary,
        tenor_summary=tenor_bucket_summary,
    )
    return output_dir


def _load_primary_metrics(run_dir: Path) -> dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    reevaluation_files = sorted(run_dir.glob("reevaluation_pooled_*_summary.json"))
    if reevaluation_files:
        reevaluation = json.loads(reevaluation_files[-1].read_text(encoding="utf-8"))
        results = reevaluation["results"]
        source = "reevaluation"
    else:
        results = {name: payload["metrics"] for name, payload in summary["results"].items()}
        source = "in_sample"
    return {"source": source, "results": results, "summary": summary}


def _format_contract_label(maturity: float, strike: float) -> str:
    return f"T={maturity:.2f}, K={strike:.0f}"


def _objective_display_name(objective: str) -> str:
    if objective == "mse":
        return "MSE"
    if objective == "entropic":
        return "Entropic"
    raise ValueError(f"Unknown objective: {objective}")


def _plot_improvement_heatmap(
    *,
    frame: pd.DataFrame,
    objective: str,
    policy_name: str,
    output_path: Path,
) -> None:
    subset = frame[
        (frame["objective"] == objective) & (frame["policy_name"] == policy_name)
    ].copy()
    grid = subset.pivot(index="maturity", columns="strike", values="improvement_vs_bs").sort_index()
    fig, axis = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    vmax = float(np.abs(grid.to_numpy(dtype=float)).max())
    image = axis.imshow(
        grid.to_numpy(dtype=float),
        aspect="auto",
        origin="lower",
        cmap="coolwarm_r",
        vmin=-vmax,
        vmax=vmax,
    )
    axis.set_title(f"{objective}: {policy_name} improvement vs BS")
    axis.set_xlabel("Strike")
    axis.set_ylabel("Maturity")
    axis.set_xticks(np.arange(len(grid.columns)))
    axis.set_xticklabels([f"{float(value):.0f}" for value in grid.columns])
    axis.set_yticks(np.arange(len(grid.index)))
    axis.set_yticklabels([f"{float(value):.2f}" for value in grid.index])
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Risk improvement")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_contract_delta_buckets(
    *,
    combined_frame: pd.DataFrame,
    objective: str,
    delta_bucket_edges: tuple[float, ...],
    output_path: Path,
) -> pd.DataFrame:
    objective_frame = combined_frame[combined_frame["objective"] == objective].copy()
    labels = practitioner._format_interval_labels(list(delta_bucket_edges))
    objective_frame["delta_bucket"] = pd.cut(
        objective_frame["bs_delta"],
        bins=list(delta_bucket_edges),
        labels=labels,
        include_lowest=True,
    )
    summary = (
        objective_frame.groupby(["contract_label", "delta_bucket"], observed=True, as_index=False)
        .agg(
            mean_residual_correction=("residual_correction", "mean"),
            mean_bs_delta=("bs_delta", "mean"),
        )
    )
    summary.to_csv(output_path.with_suffix(".csv"), index=False)

    fig, axis = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    for contract_label, group in summary.groupby("contract_label", sort=False):
        ordered = group.sort_values("mean_bs_delta")
        axis.plot(
            ordered["mean_bs_delta"],
            ordered["mean_residual_correction"],
            marker="o",
            linewidth=2.0,
            label=contract_label,
        )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    axis.set_xlabel("Mean BS delta in bucket")
    axis.set_ylabel("Mean residual correction")
    axis.set_title(f"{objective}: residual correction by BS-delta bucket across contracts")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def _plot_contract_top_feature_bars(
    *,
    frame: pd.DataFrame,
    objective: str,
    output_path: Path,
) -> None:
    subset = frame[frame["objective"] == objective].copy()
    pivot = subset.pivot(index="contract_label", columns="feature", values="r2").fillna(0.0)
    top_features = (
        subset.groupby("feature", as_index=False)["r2"]
        .mean()
        .sort_values("r2", ascending=False)
        .head(4)["feature"]
        .tolist()
    )
    pivot = pivot[top_features]

    fig, axis = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
    x = np.arange(len(pivot.index), dtype=float)
    width = 0.18 if len(top_features) >= 4 else 0.8 / max(len(top_features), 1)
    for idx, feature in enumerate(top_features):
        offset = (idx - (len(top_features) - 1) / 2.0) * width
        axis.bar(x + offset, pivot[feature].to_numpy(dtype=float), width=width, label=feature)
    axis.set_xticks(x)
    axis.set_xticklabels(list(pivot.index), rotation=20, ha="right")
    axis.set_ylabel("Univariate $R^2$")
    axis.set_title(f"{objective}: leading residual-correction drivers across contracts")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../conf", config_name="contract_generalization_sweep")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)

    project_root = Path(__file__).resolve().parents[1]
    python_executable = config.python_executable or sys.executable

    scenarios = (config.baseline,) + config.contracts
    records: list[dict[str, Any]] = []

    for scenario in scenarios:
        scenario_slug = scenario.label
        objective_dirs: dict[str, Path] = {}
        analysis_dirs: dict[str, Path] = {}

        for objective, config_name in (
            ("mse", config.mse_config_name),
            ("entropic", config.entropic_config_name),
        ):
            existing_run = None
            if scenario.existing_run_dirs is not None:
                existing_run = scenario.existing_run_dirs.get(objective)
            if existing_run:
                run_dir = _ensure_exists(_resolve_path(project_root, existing_run), f"Existing {objective} run dir")
            else:
                run_dir = _ensure_experiment_run(
                    project_root=project_root,
                    python_executable=python_executable,
                    config_name=config_name,
                    scenario=scenario,
                    objective=objective,
                    run_dir=output_root / "runs" / objective / scenario_slug,
                )

            existing_analysis = None
            if scenario.existing_analysis_dirs is not None:
                existing_analysis = scenario.existing_analysis_dirs.get(objective)
            if existing_analysis:
                analysis_dir = _ensure_exists(
                    _resolve_path(project_root, existing_analysis),
                    f"Existing {objective} analysis dir",
                )
            else:
                analysis_dir = _ensure_residual_mapping_analysis(
                    project_root=project_root,
                    python_executable=python_executable,
                    source_run_dir=run_dir,
                    analysis_dir=output_root / "analysis" / objective / scenario_slug,
                )

            objective_dirs[objective] = run_dir
            analysis_dirs[objective] = analysis_dir

        comparison_dir = _create_objective_comparison_bundle(
            output_dir=output_root / "per_contract_objective_comparison" / scenario_slug,
            left_analysis_dir=analysis_dirs["mse"],
            right_analysis_dir=analysis_dirs["entropic"],
        )
        practitioner_dir = _create_practitioner_bundle(
            output_dir=output_root / "per_contract_practitioner_comparison" / scenario_slug,
            left_analysis_dir=analysis_dirs["mse"],
            right_analysis_dir=analysis_dirs["entropic"],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
        )

        records.append(
            {
                "label": scenario.label,
                "strike": scenario.strike,
                "maturity": scenario.maturity,
                "contract_label": _format_contract_label(scenario.maturity, scenario.strike),
                "run_dirs": {key: str(value) for key, value in objective_dirs.items()},
                "analysis_dirs": {key: str(value) for key, value in analysis_dirs.items()},
                "comparison_dir": str(comparison_dir),
                "practitioner_dir": str(practitioner_dir),
            }
        )

    performance_rows: list[dict[str, Any]] = []
    top_feature_rows: list[dict[str, Any]] = []
    feature_frames: list[pd.DataFrame] = []

    for record in records:
        for objective in ("mse", "entropic"):
            run_dir = Path(record["run_dirs"][objective])
            metrics_bundle = _load_primary_metrics(run_dir)
            results = metrics_bundle["results"]
            bs_risk = float(results["bs_delta"]["risk"])
            for policy_name in ("bs_delta", "deep", "residual"):
                metrics = results[policy_name]
                performance_rows.append(
                    {
                        "scenario": record["label"],
                        "contract_label": record["contract_label"],
                        "maturity": record["maturity"],
                        "strike": record["strike"],
                        "objective": _objective_display_name(objective),
                        "metric_source": metrics_bundle["source"],
                        "policy_name": policy_name,
                        "risk": float(metrics["risk"]),
                        "turnover": float(metrics["turnover"]),
                        "mean_transaction_cost": float(metrics["mean_transaction_cost"]),
                        "improvement_vs_bs": bs_risk - float(metrics["risk"]),
                    }
                )

            analysis_summary = json.loads(
                (Path(record["analysis_dirs"][objective]) / "analysis_summary.json").read_text(encoding="utf-8")
            )
            univariate = pd.read_csv(Path(record["analysis_dirs"][objective]) / "univariate_explanatory_power.csv")
            top_univariate = (
                univariate.sort_values("r2", ascending=False)
                [["feature", "r2", "correlation"]]
                .head(5)
                .copy()
            )
            top_univariate["scenario"] = record["label"]
            top_univariate["contract_label"] = record["contract_label"]
            top_univariate["maturity"] = record["maturity"]
            top_univariate["strike"] = record["strike"]
            top_univariate["objective"] = _objective_display_name(objective)
            top_feature_rows.extend(top_univariate.to_dict(orient="records"))

            frame = pd.read_csv(Path(record["analysis_dirs"][objective]) / "on_policy_feature_frame.csv")
            frame["scenario"] = record["label"]
            frame["contract_label"] = record["contract_label"]
            frame["maturity"] = record["maturity"]
            frame["strike"] = record["strike"]
            frame["objective"] = _objective_display_name(objective)
            feature_frames.append(frame)

    aggregate_dir = output_root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    performance_summary = pd.DataFrame(performance_rows)
    performance_summary.to_csv(aggregate_dir / "contract_performance_summary.csv", index=False)

    top_feature_summary = pd.DataFrame(top_feature_rows)
    top_feature_summary.to_csv(aggregate_dir / "contract_top_univariate_summary.csv", index=False)

    combined_feature_frame = pd.concat(feature_frames, ignore_index=True)
    combined_feature_frame.to_csv(aggregate_dir / "combined_on_policy_feature_frame.csv", index=False)

    for objective in ("MSE", "Entropic"):
        objective_slug = objective.lower()
        for policy_name in ("deep", "residual"):
            _plot_improvement_heatmap(
                frame=performance_summary,
                objective=objective,
                policy_name=policy_name,
                output_path=aggregate_dir / f"{objective_slug}_{policy_name}_improvement_heatmap.png",
            )
        _plot_contract_delta_buckets(
            combined_frame=combined_feature_frame,
            objective=objective,
            delta_bucket_edges=config.delta_bucket_edges,
            output_path=aggregate_dir / f"{objective_slug}_delta_bucket_by_contract.png",
        )
        _plot_contract_top_feature_bars(
            frame=top_feature_summary,
            objective=objective,
            output_path=aggregate_dir / f"{objective_slug}_top_feature_r2_by_contract.png",
        )

    summary_payload = {
        "scenarios": records,
        "aggregate_dir": str(aggregate_dir),
    }
    (output_root / "contract_sweep_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Contract generalization output dir: {output_root}")
    print()
    print("Performance summary (risk improvement vs BS):")
    display = (
        performance_summary[performance_summary["policy_name"].isin(["deep", "residual"])]
        .pivot_table(
            index=["objective", "contract_label"],
            columns="policy_name",
            values="improvement_vs_bs",
        )
        .reset_index()
    )
    print(tabulate(display.to_dict(orient="records"), headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
