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


@dataclass(frozen=True, slots=True)
class RobustnessSuiteConfig:
    architecture_run_dirs: tuple[str, ...]
    seed_run_dirs: tuple[str, ...]
    ablation_run_dirs: tuple[str, ...]


def _config_from_hydra(cfg: DictConfig) -> RobustnessSuiteConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)

    def _coerce_list(key: str) -> tuple[str, ...]:
        raw = resolved.get(key, [])
        if not isinstance(raw, list):
            raise ValueError(f"{key} must be a list of run directories.")
        return tuple(str(item) for item in raw)

    return RobustnessSuiteConfig(
        architecture_run_dirs=_coerce_list("architecture_run_dirs"),
        seed_run_dirs=_coerce_list("seed_run_dirs"),
        ablation_run_dirs=_coerce_list("ablation_run_dirs"),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _resolve_run_dir(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Run directory does not exist: {path}")
    summary_path = path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.json is missing under run directory: {path}")
    return path


def _hidden_size_label(hidden_sizes: list[int]) -> str:
    return "x".join(str(size) for size in hidden_sizes)


def _architecture_sort_key(label: str) -> tuple[int, int, tuple[int, ...]]:
    parts = tuple(int(part) for part in label.split("x"))
    return (len(parts), parts[0], parts)


def _load_run_summary(path: Path) -> dict[str, Any]:
    payload = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    reevaluation_candidates = sorted(path.glob("reevaluation_pooled_*_summary.json"))
    reevaluation_payload = None
    if reevaluation_candidates:
        reevaluation_payload = json.loads(reevaluation_candidates[-1].read_text(encoding="utf-8"))
    return {
        "run_dir": path,
        "summary": payload,
        "reevaluation": reevaluation_payload,
    }


def _result_rows(
    *,
    runs: list[dict[str, Any]],
    cohort: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        summary = run["summary"]
        config = summary["config"]
        hidden_label = _hidden_size_label(config["hidden_sizes"])
        reevaluation = run["reevaluation"]
        for policy_name in ("bs_delta", "deep", "residual"):
            metrics = summary["results"][policy_name]["metrics"]
            row = {
                "cohort": cohort,
                "run_dir": str(run["run_dir"]),
                "seed": int(config["seed"]),
                "objective": str(config["objective"]),
                "transaction_cost_rate": float(config["transaction_cost_rate"]),
                "hidden_sizes": hidden_label,
                "policy_name": policy_name,
                "risk": float(metrics["risk"]),
                "mean_pnl": float(metrics["mean_pnl"]),
                "pnl_std": float(metrics["pnl_std"]),
                "turnover": float(metrics["turnover"]),
                "mean_transaction_cost": float(metrics["mean_transaction_cost"]),
            }
            if reevaluation is not None:
                reevaluation_metrics = reevaluation["results"][policy_name]
                row.update(
                    {
                        "reeval_risk": float(reevaluation_metrics["risk"]),
                        "reeval_turnover": float(reevaluation_metrics["turnover"]),
                        "reeval_mean_pnl": float(reevaluation_metrics["mean_pnl"]),
                        "reeval_pnl_std": float(reevaluation_metrics["pnl_std"]),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _paired_policy_table(frame: pd.DataFrame) -> pd.DataFrame:
    pivot = frame.pivot_table(
        index=["cohort", "run_dir", "seed", "objective", "transaction_cost_rate", "hidden_sizes"],
        columns="policy_name",
        values=["risk", "turnover", "mean_transaction_cost", "reeval_risk", "reeval_turnover"],
    )
    pivot.columns = [
        f"{metric}_{policy}"
        for metric, policy in pivot.columns.to_flat_index()
    ]
    table = pivot.reset_index()
    table["deep_minus_bs_risk"] = table["risk_deep"] - table["risk_bs_delta"]
    table["residual_minus_bs_risk"] = table["risk_residual"] - table["risk_bs_delta"]
    table["residual_minus_deep_risk"] = table["risk_residual"] - table["risk_deep"]
    if "reeval_risk_bs_delta" in table.columns:
        table["reeval_deep_minus_bs_risk"] = (
            table["reeval_risk_deep"] - table["reeval_risk_bs_delta"]
        )
        table["reeval_residual_minus_bs_risk"] = (
            table["reeval_risk_residual"] - table["reeval_risk_bs_delta"]
        )
        table["reeval_residual_minus_deep_risk"] = (
            table["reeval_risk_residual"] - table["reeval_risk_deep"]
        )
    return table


def _architecture_summary(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "hidden_sizes",
        "risk_bs_delta",
        "risk_deep",
        "risk_residual",
        "deep_minus_bs_risk",
        "residual_minus_bs_risk",
        "turnover_bs_delta",
        "turnover_deep",
        "turnover_residual",
    ]
    optional_columns = [
        "reeval_risk_bs_delta",
        "reeval_risk_deep",
        "reeval_risk_residual",
        "reeval_deep_minus_bs_risk",
        "reeval_residual_minus_bs_risk",
        "reeval_turnover_bs_delta",
        "reeval_turnover_deep",
        "reeval_turnover_residual",
    ]
    columns.extend([column for column in optional_columns if column in frame.columns])
    ordered = frame.copy()
    ordered["_sort_key"] = ordered["hidden_sizes"].map(_architecture_sort_key)
    ordered = ordered.sort_values("_sort_key").drop(columns="_sort_key")
    return ordered[columns].reset_index(drop=True)


def _seed_summary(frame: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        "risk_bs_delta",
        "risk_deep",
        "risk_residual",
        "deep_minus_bs_risk",
        "residual_minus_bs_risk",
        "residual_minus_deep_risk",
        "turnover_bs_delta",
        "turnover_deep",
        "turnover_residual",
    ]
    optional_columns = [
        "reeval_risk_bs_delta",
        "reeval_risk_deep",
        "reeval_risk_residual",
        "reeval_deep_minus_bs_risk",
        "reeval_residual_minus_bs_risk",
        "reeval_residual_minus_deep_risk",
    ]
    numeric_columns.extend([column for column in optional_columns if column in frame.columns])
    summary = (
        frame[numeric_columns]
        .agg(["mean", "std", "min", "max"])
        .transpose()
        .reset_index()
        .rename(columns={"index": "metric"})
    )
    return summary


def _ablation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "transaction_cost_rate",
        "risk_bs_delta",
        "risk_deep",
        "risk_residual",
        "deep_minus_bs_risk",
        "residual_minus_bs_risk",
        "turnover_bs_delta",
        "turnover_deep",
        "turnover_residual",
    ]
    optional_columns = [
        "reeval_risk_bs_delta",
        "reeval_risk_deep",
        "reeval_risk_residual",
        "reeval_deep_minus_bs_risk",
        "reeval_residual_minus_bs_risk",
        "reeval_turnover_bs_delta",
        "reeval_turnover_deep",
        "reeval_turnover_residual",
    ]
    columns.extend([column for column in optional_columns if column in frame.columns])
    return frame.sort_values("transaction_cost_rate")[columns].reset_index(drop=True)


def _plot_architecture_risk_improvement(frame: pd.DataFrame, output_path: Path) -> None:
    ordered = frame.copy()
    x = np.arange(len(ordered), dtype=float)
    width = 0.35
    fig, axis = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    axis.bar(x - width / 2.0, ordered["deep_minus_bs_risk"], width=width, label="Deep - BS")
    axis.bar(
        x + width / 2.0,
        ordered["residual_minus_bs_risk"],
        width=width,
        label="Residual - BS",
    )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
    axis.set_xticks(x)
    axis.set_xticklabels(ordered["hidden_sizes"], rotation=20, ha="right")
    axis.set_ylabel("Risk difference")
    axis.set_title("Architecture sweep: risk difference vs BS delta")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_architecture_turnover_tradeoff(frame: pd.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    colors = {"bs_delta": "black", "deep": "tab:blue", "residual": "tab:orange"}
    markers = {"bs_delta": "o", "deep": "s", "residual": "^"}
    for _, row in frame.iterrows():
        for policy_name in ("bs_delta", "deep", "residual"):
            axis.scatter(
                row[f"turnover_{policy_name}"],
                row[f"risk_{policy_name}"],
                color=colors[policy_name],
                marker=markers[policy_name],
                s=55,
            )
            axis.annotate(
                f"{row['hidden_sizes']}:{policy_name}",
                (row[f"turnover_{policy_name}"], row[f"risk_{policy_name}"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    axis.set_xlabel("Turnover")
    axis.set_ylabel("Risk")
    axis.set_title("Architecture sweep: risk / turnover trade-off")
    axis.grid(alpha=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_seed_risk_distribution(frame: pd.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    policies = ["bs_delta", "deep", "residual"]
    x = np.arange(len(policies), dtype=float)
    for idx, policy in enumerate(policies):
        values = frame[f"risk_{policy}"].to_numpy(dtype=float)
        jitter = np.linspace(-0.08, 0.08, num=max(len(values), 1))
        axis.scatter(
            np.full(values.shape, x[idx]) + jitter,
            values,
            s=45,
            alpha=0.85,
            label=policy if idx == 0 else None,
        )
        axis.hlines(
            values.mean(),
            x[idx] - 0.18,
            x[idx] + 0.18,
            colors="black",
            linewidth=2.0,
        )
    axis.set_xticks(x)
    axis.set_xticklabels(policies)
    axis.set_ylabel("Risk")
    axis.set_title("Main architecture across seeds")
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_seed_improvement_distribution(frame: pd.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    columns = ["deep_minus_bs_risk", "residual_minus_bs_risk", "residual_minus_deep_risk"]
    labels = ["Deep - BS", "Residual - BS", "Residual - Deep"]
    x = np.arange(len(columns), dtype=float)
    for idx, column in enumerate(columns):
        values = frame[column].to_numpy(dtype=float)
        jitter = np.linspace(-0.08, 0.08, num=max(len(values), 1))
        axis.scatter(
            np.full(values.shape, x[idx]) + jitter,
            values,
            s=45,
            alpha=0.85,
        )
        axis.hlines(
            values.mean(),
            x[idx] - 0.18,
            x[idx] + 0.18,
            colors="black",
            linewidth=2.0,
        )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Risk difference")
    axis.set_title("Seed sweep: paired risk differences")
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation_cost_tradeoff(frame: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(11, 4.5), constrained_layout=True)
    policies = ["bs_delta", "deep", "residual"]
    labels = ["BS delta", "Deep", "Residual"]
    for axis, metric, ylabel in (
        (axes[0], "risk", "Risk"),
        (axes[1], "turnover", "Turnover"),
    ):
        for policy_name, label in zip(policies, labels, strict=True):
            axis.plot(
                frame["transaction_cost_rate"],
                frame[f"{metric}_{policy_name}"],
                marker="o",
                linewidth=2.0,
                label=label,
            )
        axis.set_xlabel("Transaction cost rate")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[0].set_title("Ablation: risk vs transaction cost")
    axes[1].set_title("Ablation: turnover vs transaction cost")
    axes[0].legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_summary_json(
    *,
    output_path: Path,
    architecture_frame: pd.DataFrame,
    seed_frame: pd.DataFrame,
    ablation_frame: pd.DataFrame,
) -> None:
    payload = {
        "architecture_best_residual": (
            architecture_frame.loc[architecture_frame["risk_residual"].idxmin()].to_dict()
            if not architecture_frame.empty
            else None
        ),
        "architecture_best_deep": (
            architecture_frame.loc[architecture_frame["risk_deep"].idxmin()].to_dict()
            if not architecture_frame.empty
            else None
        ),
        "seed_mean_differences": (
            seed_frame[
                [
                    "deep_minus_bs_risk",
                    "residual_minus_bs_risk",
                    "residual_minus_deep_risk",
                ]
            ]
            .mean()
            .to_dict()
            if not seed_frame.empty
            else {}
        ),
        "ablation_rows": ablation_frame.to_dict(orient="records"),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(version_base="1.3", config_path="../conf", config_name="robustness_suite_analysis")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    architecture_runs = [_load_run_summary(_resolve_run_dir(path)) for path in config.architecture_run_dirs]
    seed_runs = [_load_run_summary(_resolve_run_dir(path)) for path in config.seed_run_dirs]
    ablation_runs = [_load_run_summary(_resolve_run_dir(path)) for path in config.ablation_run_dirs]

    architecture_long = _result_rows(runs=architecture_runs, cohort="architecture")
    seed_long = _result_rows(runs=seed_runs, cohort="seed")
    ablation_long = _result_rows(runs=ablation_runs, cohort="ablation")
    run_manifest = pd.concat(
        [frame for frame in (architecture_long, seed_long, ablation_long) if not frame.empty],
        ignore_index=True,
    )
    run_manifest.to_csv(output_dir / "run_manifest.csv", index=False)

    architecture_paired = _paired_policy_table(architecture_long) if not architecture_long.empty else pd.DataFrame()
    seed_paired = _paired_policy_table(seed_long) if not seed_long.empty else pd.DataFrame()
    ablation_paired = _paired_policy_table(ablation_long) if not ablation_long.empty else pd.DataFrame()

    architecture_summary = (
        _architecture_summary(architecture_paired) if not architecture_paired.empty else pd.DataFrame()
    )
    seed_summary = _seed_summary(seed_paired) if not seed_paired.empty else pd.DataFrame()
    ablation_summary = _ablation_summary(ablation_paired) if not ablation_paired.empty else pd.DataFrame()

    architecture_paired.to_csv(output_dir / "architecture_runs.csv", index=False)
    seed_paired.to_csv(output_dir / "seed_runs.csv", index=False)
    ablation_paired.to_csv(output_dir / "ablation_runs.csv", index=False)
    architecture_summary.to_csv(output_dir / "architecture_summary.csv", index=False)
    seed_summary.to_csv(output_dir / "seed_summary.csv", index=False)
    ablation_summary.to_csv(output_dir / "ablation_summary.csv", index=False)

    if not architecture_summary.empty:
        _plot_architecture_risk_improvement(
            architecture_summary,
            output_dir / "architecture_risk_improvement.png",
        )
        _plot_architecture_turnover_tradeoff(
            architecture_summary,
            output_dir / "architecture_turnover_tradeoff.png",
        )
    if not seed_paired.empty:
        _plot_seed_risk_distribution(
            seed_paired,
            output_dir / "seed_risk_distribution.png",
        )
        _plot_seed_improvement_distribution(
            seed_paired,
            output_dir / "seed_improvement_distribution.png",
        )
    if not ablation_summary.empty:
        _plot_ablation_cost_tradeoff(
            ablation_summary,
            output_dir / "ablation_cost_tradeoff.png",
        )

    _write_summary_json(
        output_path=output_dir / "robustness_summary.json",
        architecture_frame=architecture_summary,
        seed_frame=seed_paired,
        ablation_frame=ablation_summary,
    )

    print(f"Robustness analysis output dir: {output_dir}")
    print()
    if not architecture_summary.empty:
        print("Architecture summary:")
        print(tabulate(architecture_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))
        print()
    if not seed_summary.empty:
        print("Seed summary:")
        print(tabulate(seed_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))
        print()
    if not ablation_summary.empty:
        print("Ablation summary:")
        print(tabulate(ablation_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
