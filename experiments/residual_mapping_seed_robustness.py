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
class SeedRobustnessConfig:
    analysis_dirs: tuple[str, ...]
    surface_num_time_slices: int


def _config_from_hydra(cfg: DictConfig) -> SeedRobustnessConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_dirs = resolved.get("analysis_dirs", [])
    if not isinstance(raw_dirs, list):
        raise ValueError("analysis_dirs must be a list of analysis directories.")
    return SeedRobustnessConfig(
        analysis_dirs=tuple(str(item) for item in raw_dirs),
        surface_num_time_slices=int(resolved["surface_num_time_slices"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _resolve_analysis_dir(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Analysis directory does not exist: {path}")
    return path


def _load_bundle(path: Path) -> dict[str, Any]:
    analysis_summary = json.loads((path / "analysis_summary.json").read_text(encoding="utf-8"))
    source_run_dir = Path(analysis_summary["source_run_dir"])
    source_summary = json.loads((source_run_dir / "summary.json").read_text(encoding="utf-8"))
    seed = int(source_summary["config"]["seed"])
    return {
        "analysis_dir": path,
        "source_run_dir": source_run_dir,
        "seed": seed,
        "analysis_summary": analysis_summary,
        "univariate": pd.read_csv(path / "univariate_explanatory_power.csv"),
        "multivariate": pd.read_csv(path / "multivariate_explanatory_power.csv"),
        "surface": pd.read_csv(path / "on_policy_inventory_surface.csv"),
    }


def _combine_with_seed(
    bundles: list[dict[str, Any]],
    *,
    key: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for bundle in bundles:
        frame = bundle[key].copy()
        frame["seed"] = bundle["seed"]
        frame["analysis_dir"] = str(bundle["analysis_dir"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _select_time_slice_values(surface_frame: pd.DataFrame, num_slices: int) -> list[float]:
    times = np.sort(surface_frame["t"].unique())
    indices = sorted(set(np.linspace(0, len(times) - 1, num=max(num_slices, 1), dtype=int)))
    return [float(times[idx]) for idx in indices]


def _plot_feature_r2_across_seeds(summary: pd.DataFrame, output_path: Path) -> None:
    ordered = summary.sort_values("mean_r2", ascending=False).reset_index(drop=True)
    x = np.arange(len(ordered), dtype=float)
    fig, axis = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    axis.bar(
        x,
        ordered["mean_r2"].to_numpy(dtype=float),
        yerr=ordered["std_r2"].fillna(0.0).to_numpy(dtype=float),
        capsize=4.0,
    )
    axis.set_xticks(x)
    axis.set_xticklabels(ordered["feature"], rotation=25, ha="right")
    axis.set_ylabel("Univariate R²")
    axis.set_title("Residual correction: feature explanatory power across seeds")
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_surface_moment_heatmap(
    *,
    surface_frame: pd.DataFrame,
    value_column: str,
    title: str,
    output_path: Path,
) -> None:
    grid = surface_frame.pivot(
        index="time_to_maturity",
        columns="log_moneyness",
        values=value_column,
    ).sort_index()
    vmax = float(np.nanmax(np.abs(grid.to_numpy())))
    fig, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    image = axis.imshow(
        grid.to_numpy(),
        aspect="auto",
        origin="lower",
        cmap="coolwarm",
        vmin=-vmax if value_column == "mean_correction" else 0.0,
        vmax=vmax if value_column == "mean_correction" else vmax,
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
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label=value_column)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_surface_slice_mean_std(
    *,
    surface_frame: pd.DataFrame,
    num_slices: int,
    output_path: Path,
) -> None:
    slice_times = _select_time_slice_values(surface_frame, num_slices)
    ncols = 2
    nrows = int(np.ceil(len(slice_times) / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12, 4.0 * nrows),
        sharex=True,
        sharey=True,
    )
    axes_array = np.atleast_1d(axes).reshape(-1)
    for axis, time_value in zip(axes_array, slice_times):
        subset = surface_frame[np.isclose(surface_frame["t"], time_value)].sort_values("spot")
        mean_values = subset["mean_correction"].to_numpy(dtype=float)
        std_values = subset["std_correction"].fillna(0.0).to_numpy(dtype=float)
        axis.plot(subset["spot"], mean_values, linewidth=2.0, label="Mean")
        axis.fill_between(
            subset["spot"],
            mean_values - std_values,
            mean_values + std_values,
            alpha=0.25,
            label="Mean ± std",
        )
        tau = float(subset["time_to_maturity"].iloc[0])
        axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        axis.set_title(f"t={time_value:.2f}, tau={tau:.2f}")
        axis.set_xlabel("Spot")
        axis.set_ylabel("Residual correction")
        axis.grid(alpha=0.25)
    for axis in axes_array[len(slice_times):]:
        axis.axis("off")
    handles, labels = axes_array[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_summary_json(
    *,
    output_path: Path,
    univariate_summary: pd.DataFrame,
    multivariate_summary: pd.DataFrame,
) -> None:
    payload = {
        "top_univariate_mean_r2": univariate_summary.head(5).to_dict(orient="records"),
        "multivariate_mean_r2": multivariate_summary.to_dict(orient="records"),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(version_base="1.3", config_path="../conf", config_name="residual_mapping_seed_robustness")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    bundles = [_load_bundle(_resolve_analysis_dir(path)) for path in config.analysis_dirs]
    univariate = _combine_with_seed(bundles, key="univariate")
    multivariate = _combine_with_seed(bundles, key="multivariate")
    surface = _combine_with_seed(bundles, key="surface")

    univariate.to_csv(output_dir / "univariate_by_seed.csv", index=False)
    multivariate.to_csv(output_dir / "multivariate_by_seed.csv", index=False)
    surface.to_csv(output_dir / "surface_by_seed.csv", index=False)

    univariate_summary = (
        univariate.groupby("feature", as_index=False)
        .agg(mean_r2=("r2", "mean"), std_r2=("r2", "std"), mean_correlation=("correlation", "mean"))
        .sort_values("mean_r2", ascending=False)
    )
    multivariate_summary = (
        multivariate.groupby("model_family", as_index=False)
        .agg(mean_r2=("r2", "mean"), std_r2=("r2", "std"))
        .sort_values("mean_r2", ascending=False)
    )
    surface_summary = (
        surface.groupby(["t", "time_to_maturity", "spot", "log_moneyness"], as_index=False)
        .agg(
            mean_correction=("residual_correction", "mean"),
            std_correction=("residual_correction", "std"),
            mean_inventory=("inventory", "mean"),
        )
    )

    univariate_summary.to_csv(output_dir / "univariate_seed_summary.csv", index=False)
    multivariate_summary.to_csv(output_dir / "multivariate_seed_summary.csv", index=False)
    surface_summary.to_csv(output_dir / "surface_seed_summary.csv", index=False)

    _plot_feature_r2_across_seeds(
        univariate_summary,
        output_dir / "feature_r2_across_seeds.png",
    )
    _plot_surface_moment_heatmap(
        surface_frame=surface_summary,
        value_column="mean_correction",
        title="On-policy residual correction mean across seeds",
        output_path=output_dir / "surface_mean_heatmap.png",
    )
    _plot_surface_moment_heatmap(
        surface_frame=surface_summary,
        value_column="std_correction",
        title="On-policy residual correction std across seeds",
        output_path=output_dir / "surface_std_heatmap.png",
    )
    _plot_surface_slice_mean_std(
        surface_frame=surface_summary,
        num_slices=config.surface_num_time_slices,
        output_path=output_dir / "surface_slice_mean_std.png",
    )

    _write_summary_json(
        output_path=output_dir / "seed_robustness_summary.json",
        univariate_summary=univariate_summary,
        multivariate_summary=multivariate_summary,
    )

    print(f"Residual mapping seed robustness output dir: {output_dir}")
    print()
    print("Univariate summary:")
    print(tabulate(univariate_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))
    print()
    print("Multivariate summary:")
    print(tabulate(multivariate_summary.to_dict(orient="records"), headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
