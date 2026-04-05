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
class ComparisonConfig:
    left_analysis_dir: str
    right_analysis_dir: str
    left_label: str
    right_label: str
    zero_inventory_num_time_slices: int
    on_policy_num_time_slices: int


def _config_from_hydra(cfg: DictConfig) -> ComparisonConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return ComparisonConfig(
        left_analysis_dir=str(resolved.get("left_analysis_dir", "")),
        right_analysis_dir=str(resolved.get("right_analysis_dir", "")),
        left_label=str(resolved["left_label"]),
        right_label=str(resolved["right_label"]),
        zero_inventory_num_time_slices=int(resolved["zero_inventory_num_time_slices"]),
        on_policy_num_time_slices=int(resolved["on_policy_num_time_slices"]),
    )


def _resolve_analysis_dir(raw: str) -> Path:
    if not raw:
        raise ValueError("Analysis directory must be provided.")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Analysis directory does not exist: {path}")
    return path


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _load_bundle(path: Path, label: str) -> dict[str, Any]:
    summary = json.loads((path / "analysis_summary.json").read_text(encoding="utf-8"))
    return {
        "label": label,
        "dir": path,
        "summary": summary,
        "feature_summary": pd.read_csv(path / "feature_summary.csv"),
        "univariate": pd.read_csv(path / "univariate_explanatory_power.csv"),
        "multivariate": pd.read_csv(path / "multivariate_explanatory_power.csv"),
        "coefficients": pd.read_csv(path / "multivariate_coefficients.csv"),
        "profiles": pd.read_csv(path / "feature_quantile_profiles.csv"),
        "surface": pd.read_csv(path / "zero_inventory_surface.csv"),
        "on_policy_surface": (
            pd.read_csv(path / "on_policy_inventory_surface.csv")
            if (path / "on_policy_inventory_surface.csv").exists()
            else pd.DataFrame()
        ),
        "inventory_slices": (
            pd.read_csv(path / "inventory_correction_slices.csv")
            if (path / "inventory_correction_slices.csv").exists()
            else pd.DataFrame()
        ),
    }


def _common_features(bundles: list[dict[str, Any]]) -> list[str]:
    feature_sets = [set(bundle["summary"]["feature_names"]) for bundle in bundles]
    return sorted(set.intersection(*feature_sets))


def _combine_table(
    bundles: list[dict[str, Any]],
    *,
    key: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for bundle in bundles:
        frame = bundle[key].copy()
        frame["objective"] = bundle["label"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _select_time_slice_values(surface_frame: pd.DataFrame, num_slices: int) -> list[float]:
    times = np.sort(surface_frame["t"].unique())
    indices = sorted(set(np.linspace(0, len(times) - 1, num=max(num_slices, 1), dtype=int)))
    return [float(times[idx]) for idx in indices]


def _zero_inventory_region_summary(bundle: dict[str, Any]) -> pd.DataFrame:
    surface = bundle["surface"].copy()
    surface["objective"] = bundle["label"]
    surface["spot_ratio"] = surface["spot"] / 100.0
    surface["moneyness_bucket"] = pd.cut(
        surface["spot_ratio"],
        bins=[-np.inf, 0.95, 1.05, np.inf],
        labels=["ITM_put", "ATM", "OTM_put"],
    )
    surface["time_bucket"] = pd.cut(
        surface["time_to_maturity"],
        bins=[-np.inf, 0.08, 0.16, np.inf],
        labels=["late", "mid", "early"],
    )
    return (
        surface.groupby(["objective", "time_bucket", "moneyness_bucket"], observed=True, as_index=False)
        .agg(
            n=("spot", "size"),
            mean_residual_correction=("residual_correction", "mean"),
            mean_abs_residual_correction=("residual_correction", lambda s: float(np.abs(s).mean())),
            mean_residual_delta=("residual_delta", "mean"),
            mean_bs_delta=("bs_delta", "mean"),
        )
    )


def _plot_feature_r2_comparison(
    *,
    frame: pd.DataFrame,
    features: list[str],
    output_path: Path,
) -> None:
    subset = frame[frame["feature"].isin(features)].copy()
    pivot = subset.pivot(index="feature", columns="objective", values="r2").reindex(features)
    objectives = list(pivot.columns)
    x = np.arange(len(features), dtype=float)
    width = 0.35 if len(objectives) == 2 else 0.8 / max(len(objectives), 1)

    fig, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    for idx, objective in enumerate(objectives):
        offset = (idx - (len(objectives) - 1) / 2.0) * width
        axis.bar(x + offset, pivot[objective].to_numpy(dtype=float), width=width, label=objective)
    axis.set_xticks(x)
    axis.set_xticklabels(features, rotation=30, ha="right")
    axis.set_ylabel("Univariate R²")
    axis.set_title("Residual correction: feature explanatory power")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_multivariate_r2_comparison(
    *,
    frame: pd.DataFrame,
    output_path: Path,
) -> None:
    pivot = frame.pivot(index="model_family", columns="objective", values="r2")
    families = list(pivot.index)
    objectives = list(pivot.columns)
    x = np.arange(len(families), dtype=float)
    width = 0.35 if len(objectives) == 2 else 0.8 / max(len(objectives), 1)

    fig, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for idx, objective in enumerate(objectives):
        offset = (idx - (len(objectives) - 1) / 2.0) * width
        axis.bar(x + offset, pivot[objective].to_numpy(dtype=float), width=width, label=objective)
    axis.set_xticks(x)
    axis.set_xticklabels(families, rotation=20, ha="right")
    axis.set_ylabel("Multivariate R²")
    axis.set_title("Residual correction: grouped surrogate fits")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_profile_comparison(
    *,
    frame: pd.DataFrame,
    features: list[str],
    output_path: Path,
) -> None:
    ncols = 2
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12, 3.7 * nrows),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes).reshape(-1)
    for axis, feature in zip(axes_array, features):
        subset = frame[frame["feature"] == feature]
        for objective, group in subset.groupby("objective", sort=False):
            group = group.sort_values("feature_mean")
            axis.plot(
                group["feature_mean"],
                group["mean_correction"],
                marker="o",
                linewidth=2.0,
                label=objective,
            )
        axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        axis.set_title(feature)
        axis.set_xlabel(feature)
        axis.set_ylabel("Mean correction")
        axis.grid(alpha=0.25)
    for axis in axes_array[len(features):]:
        axis.axis("off")
    handles, labels = axes_array[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(set(frame["objective"])), frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_zero_inventory_heatmap_comparison(
    *,
    bundles: list[dict[str, Any]],
    surface_key: str,
    output_path: Path,
    title_prefix: str,
) -> None:
    grids = []
    vmax = 0.0
    for bundle in bundles:
        surface = bundle[surface_key]
        if surface.empty:
            return
        grid = surface.pivot(
            index="time_to_maturity",
            columns="log_moneyness",
            values="residual_correction",
        ).sort_index()
        grids.append((bundle["label"], grid))
        vmax = max(vmax, float(np.abs(grid.to_numpy()).max()))

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(grids),
        figsize=(6 * len(grids), 4.8),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes)
    for axis, (label, grid) in zip(axes_array, grids):
        image = axis.imshow(
            grid.to_numpy(),
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
        )
        axis.set_title(f"{label}: {title_prefix}")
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


def _plot_zero_inventory_slice_comparison(
    *,
    bundles: list[dict[str, Any]],
    surface_key: str,
    num_slices: int,
    output_path: Path,
) -> None:
    if any(bundle[surface_key].empty for bundle in bundles):
        return
    slice_times = _select_time_slice_values(bundles[0][surface_key], num_slices)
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
        for bundle in bundles:
            subset = bundle[surface_key][np.isclose(bundle[surface_key]["t"], time_value)].sort_values("spot")
            axis.plot(
                subset["spot"],
                subset["residual_correction"],
                linewidth=2.0,
                label=bundle["label"],
            )
        tau = float(
            bundles[0][surface_key][np.isclose(bundles[0][surface_key]["t"], time_value)]["time_to_maturity"].iloc[0]
        )
        representative_inventory = float(
            bundles[0][surface_key][np.isclose(bundles[0][surface_key]["t"], time_value)]["inventory"].median()
        )
        axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        axis.set_title(f"t={time_value:.2f}, tau={tau:.2f}, med inv={representative_inventory:.2f}")
        axis.set_xlabel("Spot")
        axis.set_ylabel("Residual correction")
        axis.grid(alpha=0.25)
    for axis in axes_array[len(slice_times):]:
        axis.axis("off")
    handles, labels = axes_array[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(bundles), frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_inventory_slice_comparison(
    *,
    bundles: list[dict[str, Any]],
    output_path: Path,
) -> None:
    if any(bundle["inventory_slices"].empty for bundle in bundles):
        return

    first = bundles[0]["inventory_slices"]
    time_values = sorted(first["t"].unique())
    spot_values = sorted(first["spot"].unique())
    fig, axes = plt.subplots(
        nrows=len(time_values),
        ncols=len(spot_values),
        figsize=(4.5 * len(spot_values), 3.8 * len(time_values)),
        sharex=True,
        sharey=True,
    )
    axes_array = np.atleast_2d(axes)
    for row_idx, time_value in enumerate(time_values):
        tau = float(
            first[np.isclose(first["t"], time_value)]["time_to_maturity"].iloc[0]
        )
        for col_idx, spot_value in enumerate(spot_values):
            axis = axes_array[row_idx, col_idx]
            for bundle in bundles:
                subset = bundle["inventory_slices"][
                    np.isclose(bundle["inventory_slices"]["t"], time_value)
                    & np.isclose(bundle["inventory_slices"]["spot"], spot_value)
                ].sort_values("inventory")
                axis.plot(
                    subset["inventory"],
                    subset["residual_correction"],
                    linewidth=2.0,
                    label=bundle["label"],
                )
            axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
            axis.set_title(f"S={spot_value:.0f}, tau={tau:.3f}")
            axis.grid(alpha=0.25)
            if row_idx == len(time_values) - 1:
                axis.set_xlabel("Inventory")
            if col_idx == 0:
                axis.set_ylabel("Residual correction")
    handles, labels = axes_array[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(bundles), frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_summary_json(
    *,
    output_path: Path,
    bundles: list[dict[str, Any]],
    common_features: list[str],
) -> None:
    payload = {
        "analysis_dirs": [
            {"label": bundle["label"], "path": str(bundle["dir"])}
            for bundle in bundles
        ],
        "common_features": common_features,
        "top_univariate": {
            bundle["label"]: bundle["univariate"]
            .sort_values("r2", ascending=False)
            [["feature", "r2", "correlation"]]
            .head(5)
            .to_dict(orient="records")
            for bundle in bundles
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(version_base="1.3", config_path="../conf", config_name="residual_mapping_comparison")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    bundles = [
        _load_bundle(_resolve_analysis_dir(config.left_analysis_dir), config.left_label),
        _load_bundle(_resolve_analysis_dir(config.right_analysis_dir), config.right_label),
    ]
    common_features = _common_features(bundles)

    univariate = _combine_table(bundles, key="univariate")
    multivariate = _combine_table(bundles, key="multivariate")
    profiles = _combine_table(bundles, key="profiles")
    consistency = pd.DataFrame(
        [
            {
                "objective": bundle["label"],
                **bundle["summary"]["consistency_summary"],
            }
            for bundle in bundles
        ]
    )
    region_summary = pd.concat(
        [_zero_inventory_region_summary(bundle) for bundle in bundles],
        ignore_index=True,
    )

    univariate.to_csv(output_dir / "univariate_comparison.csv", index=False)
    multivariate.to_csv(output_dir / "multivariate_comparison.csv", index=False)
    profiles.to_csv(output_dir / "feature_profile_comparison.csv", index=False)
    consistency.to_csv(output_dir / "consistency_comparison.csv", index=False)
    region_summary.to_csv(output_dir / "zero_inventory_region_summary.csv", index=False)

    _plot_feature_r2_comparison(
        frame=univariate,
        features=common_features,
        output_path=output_dir / "feature_r2_comparison.png",
    )
    _plot_multivariate_r2_comparison(
        frame=multivariate,
        output_path=output_dir / "multivariate_r2_comparison.png",
    )
    _plot_feature_profile_comparison(
        frame=profiles,
        features=common_features,
        output_path=output_dir / "feature_profile_comparison.png",
    )
    _plot_zero_inventory_heatmap_comparison(
        bundles=bundles,
        surface_key="surface",
        output_path=output_dir / "zero_inventory_heatmap_comparison.png",
        title_prefix="inventory = 0",
    )
    _plot_zero_inventory_slice_comparison(
        bundles=bundles,
        surface_key="surface",
        num_slices=config.zero_inventory_num_time_slices,
        output_path=output_dir / "zero_inventory_slice_comparison.png",
    )
    _plot_zero_inventory_heatmap_comparison(
        bundles=bundles,
        surface_key="on_policy_surface",
        output_path=output_dir / "on_policy_inventory_heatmap_comparison.png",
        title_prefix="representative on-policy inventory",
    )
    _plot_zero_inventory_slice_comparison(
        bundles=bundles,
        surface_key="on_policy_surface",
        num_slices=config.on_policy_num_time_slices,
        output_path=output_dir / "on_policy_inventory_slice_comparison.png",
    )
    _plot_inventory_slice_comparison(
        bundles=bundles,
        output_path=output_dir / "inventory_slice_comparison.png",
    )

    _write_summary_json(
        output_path=output_dir / "comparison_summary.json",
        bundles=bundles,
        common_features=common_features,
    )

    print(f"Residual mapping comparison output dir: {output_dir}")
    print()
    print("Common features:")
    print(", ".join(common_features))
    print()
    print("Consistency comparison:")
    print(tabulate(consistency.to_dict(orient='records'), headers='keys', floatfmt='.8f'))
    print()
    print("Top univariate explanatory power by objective:")
    for bundle in bundles:
        print(bundle["label"])
        table = (
            bundle["univariate"]
            .sort_values("r2", ascending=False)
            [["feature", "r2", "correlation"]]
            .head(min(7, len(bundle["univariate"])))
        )
        print(tabulate(table.to_dict(orient="records"), headers="keys", floatfmt=".6f"))
        print()


if __name__ == "__main__":
    main()
