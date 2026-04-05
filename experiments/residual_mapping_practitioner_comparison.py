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
class PractitionerComparisonConfig:
    analysis_dirs: tuple[str, ...]
    labels: tuple[str, ...]
    delta_bucket_edges: tuple[float, ...]
    vega_num_buckets: int


def _config_from_hydra(cfg: DictConfig) -> PractitionerComparisonConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_dirs = resolved.get("analysis_dirs", [])
    raw_labels = resolved.get("labels", [])
    raw_delta_edges = resolved.get("delta_bucket_edges", [])
    if not isinstance(raw_dirs, list) or not isinstance(raw_labels, list):
        raise ValueError("analysis_dirs and labels must be lists.")
    if len(raw_dirs) != len(raw_labels):
        raise ValueError("analysis_dirs and labels must have the same length.")
    if not isinstance(raw_delta_edges, list) or len(raw_delta_edges) < 2:
        raise ValueError("delta_bucket_edges must contain at least two values.")
    return PractitionerComparisonConfig(
        analysis_dirs=tuple(str(item) for item in raw_dirs),
        labels=tuple(str(item) for item in raw_labels),
        delta_bucket_edges=tuple(float(item) for item in raw_delta_edges),
        vega_num_buckets=int(resolved["vega_num_buckets"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _resolve_analysis_dir(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Analysis directory does not exist: {path}")
    return path


def _format_interval_labels(edges: list[float]) -> list[str]:
    labels: list[str] = []
    for left, right in zip(edges[:-1], edges[1:]):
        labels.append(f"[{left:.1f}, {right:.1f}]")
    return labels


def _load_bundle(path: Path, label: str) -> dict[str, Any]:
    analysis_summary = json.loads((path / "analysis_summary.json").read_text(encoding="utf-8"))
    source_run_dir = Path(analysis_summary["source_run_dir"])
    source_summary = json.loads((source_run_dir / "summary.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(path / "on_policy_feature_frame.csv")
    frame["label"] = label
    return {
        "label": label,
        "analysis_dir": path,
        "source_run_dir": source_run_dir,
        "source_summary": source_summary,
        "analysis_summary": analysis_summary,
        "frame": frame,
    }


def _assign_common_buckets(
    *,
    bundles: list[dict[str, Any]],
    delta_edges: tuple[float, ...],
    vega_num_buckets: int,
) -> tuple[list[str], list[str]]:
    combined = pd.concat([bundle["frame"] for bundle in bundles], ignore_index=True)
    maturity = float(combined["time_to_maturity"].max())

    delta_edges_list = list(delta_edges)
    delta_labels = _format_interval_labels(delta_edges_list)

    vega_quantiles = np.linspace(0.0, 1.0, num=max(vega_num_buckets, 1) + 1)
    vega_edges = np.quantile(combined["bs_vega"].to_numpy(dtype=float), vega_quantiles)
    vega_edges = np.unique(vega_edges)
    if vega_edges.shape[0] < 2:
        vega_edges = np.array([combined["bs_vega"].min(), combined["bs_vega"].max() + 1e-6])
    vega_labels = [f"Q{idx + 1}" for idx in range(vega_edges.shape[0] - 1)]

    tenor_edges = [-np.inf, maturity / 3.0, 2.0 * maturity / 3.0, np.inf]
    tenor_labels = ["late", "mid", "early"]

    for bundle in bundles:
        frame = bundle["frame"].copy()
        frame["delta_bucket"] = pd.cut(
            frame["bs_delta"],
            bins=delta_edges_list,
            labels=delta_labels,
            include_lowest=True,
        )
        frame["vega_bucket"] = pd.cut(
            frame["bs_vega"],
            bins=vega_edges,
            labels=vega_labels,
            include_lowest=True,
        )
        frame["tenor_bucket"] = pd.cut(
            frame["time_to_maturity"],
            bins=tenor_edges,
            labels=tenor_labels,
            include_lowest=True,
        )
        bundle["frame"] = frame
    return delta_labels, vega_labels


def _bucket_summary(
    frame: pd.DataFrame,
    *,
    group_columns: list[str],
) -> pd.DataFrame:
    return (
        frame.groupby(group_columns, observed=True, as_index=False)
        .agg(
            n=("residual_correction", "size"),
            mean_residual_correction=("residual_correction", "mean"),
            mean_abs_residual_correction=("residual_correction", lambda s: float(np.abs(s).mean())),
            mean_residual_delta=("residual_delta", "mean"),
            mean_bs_delta=("bs_delta", "mean"),
            mean_bs_vega=("bs_vega", "mean"),
            mean_inventory=("inventory", "mean"),
            mean_trade_to_target=("trade_to_target", "mean"),
        )
    )


def _plot_bucket_lines(
    *,
    frame: pd.DataFrame,
    bucket_column: str,
    x_column: str,
    xlabel: str,
    title: str,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    for label, group in frame.groupby("label", sort=False):
        ordered = group.sort_values(x_column)
        axis.plot(
            ordered[x_column],
            ordered["mean_residual_correction"],
            marker="o",
            linewidth=2.0,
            label=label,
        )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Mean residual correction")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_bucket_heatmaps(
    *,
    frame: pd.DataFrame,
    bucket_column: str,
    bucket_order: list[str],
    output_path: Path,
    title: str,
) -> None:
    labels = list(frame["label"].unique())
    vmax = float(np.abs(frame["mean_residual_correction"]).max())
    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(labels),
        figsize=(6 * len(labels), 4.6),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes)
    for axis, label in zip(axes_array, labels):
        subset = frame[frame["label"] == label].copy()
        pivot = (
            subset.pivot(index="tenor_bucket", columns=bucket_column, values="mean_residual_correction")
            .reindex(index=["late", "mid", "early"], columns=bucket_order)
        )
        image = axis.imshow(
            pivot.to_numpy(dtype=float),
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
        )
        axis.set_title(f"{label}: {title}")
        axis.set_xlabel(bucket_column.replace("_", " "))
        axis.set_ylabel("tenor bucket")
        axis.set_xticks(np.arange(len(bucket_order)))
        axis.set_xticklabels(bucket_order, rotation=30, ha="right")
        axis.set_yticks(np.arange(3))
        axis.set_yticklabels(["late", "mid", "early"])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Mean correction")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_summary_json(
    *,
    output_path: Path,
    delta_summary: pd.DataFrame,
    vega_summary: pd.DataFrame,
    tenor_summary: pd.DataFrame,
) -> None:
    payload = {
        "delta_bucket_head": delta_summary.head(12).to_dict(orient="records"),
        "vega_bucket_head": vega_summary.head(12).to_dict(orient="records"),
        "tenor_bucket_summary": tenor_summary.to_dict(orient="records"),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(version_base="1.3", config_path="../conf", config_name="residual_mapping_practitioner_comparison")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    bundles = [
        _load_bundle(_resolve_analysis_dir(path), label)
        for path, label in zip(config.analysis_dirs, config.labels)
    ]
    delta_labels, vega_labels = _assign_common_buckets(
        bundles=bundles,
        delta_edges=config.delta_bucket_edges,
        vega_num_buckets=config.vega_num_buckets,
    )
    combined = pd.concat([bundle["frame"] for bundle in bundles], ignore_index=True)

    delta_bucket_summary = _bucket_summary(combined, group_columns=["label", "delta_bucket"])
    vega_bucket_summary = _bucket_summary(combined, group_columns=["label", "vega_bucket"])
    tenor_bucket_summary = _bucket_summary(combined, group_columns=["label", "tenor_bucket"])
    delta_tenor_summary = _bucket_summary(combined, group_columns=["label", "tenor_bucket", "delta_bucket"])
    vega_tenor_summary = _bucket_summary(combined, group_columns=["label", "tenor_bucket", "vega_bucket"])

    delta_bucket_summary.to_csv(output_dir / "delta_bucket_summary.csv", index=False)
    vega_bucket_summary.to_csv(output_dir / "vega_bucket_summary.csv", index=False)
    tenor_bucket_summary.to_csv(output_dir / "tenor_bucket_summary.csv", index=False)
    delta_tenor_summary.to_csv(output_dir / "delta_tenor_summary.csv", index=False)
    vega_tenor_summary.to_csv(output_dir / "vega_tenor_summary.csv", index=False)

    _plot_bucket_lines(
        frame=delta_bucket_summary,
        bucket_column="delta_bucket",
        x_column="mean_bs_delta",
        xlabel="Mean BS delta in bucket",
        title="Residual correction by BS-delta bucket",
        output_path=output_dir / "delta_bucket_comparison.png",
    )
    _plot_bucket_lines(
        frame=vega_bucket_summary,
        bucket_column="vega_bucket",
        x_column="mean_bs_vega",
        xlabel="Mean BS vega in bucket",
        title="Residual correction by BS-vega bucket",
        output_path=output_dir / "vega_bucket_comparison.png",
    )
    _plot_bucket_heatmaps(
        frame=delta_tenor_summary,
        bucket_column="delta_bucket",
        bucket_order=delta_labels,
        output_path=output_dir / "delta_tenor_heatmap_comparison.png",
        title="delta bucket × tenor bucket",
    )
    _plot_bucket_heatmaps(
        frame=vega_tenor_summary,
        bucket_column="vega_bucket",
        bucket_order=vega_labels,
        output_path=output_dir / "vega_tenor_heatmap_comparison.png",
        title="vega bucket × tenor bucket",
    )

    _write_summary_json(
        output_path=output_dir / "practitioner_summary.json",
        delta_summary=delta_bucket_summary,
        vega_summary=vega_bucket_summary,
        tenor_summary=tenor_bucket_summary,
    )

    print(f"Residual mapping practitioner comparison output dir: {output_dir}")
    print()
    print("Delta bucket summary:")
    print(tabulate(delta_bucket_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))
    print()
    print("Tenor bucket summary:")
    print(tabulate(tenor_bucket_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
