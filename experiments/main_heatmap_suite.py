from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd

import paper_suite_common as common


@dataclass(frozen=True, slots=True)
class HeatmapSuiteConfig:
    weekly_suite_dir: str
    num_moneyness_bins: int
    num_time_bins: int


def _config_from_hydra(cfg: DictConfig) -> HeatmapSuiteConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return HeatmapSuiteConfig(
        weekly_suite_dir=str(resolved.get("weekly_suite_dir", "")),
        num_moneyness_bins=int(resolved["num_moneyness_bins"]),
        num_time_bins=int(resolved["num_time_bins"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _binned_heatmap(
    frame: pd.DataFrame,
    *,
    value_column: str,
    num_moneyness_bins: int,
    num_time_bins: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = frame.copy()
    working["moneyness_bin"] = pd.cut(
        working["log_moneyness"],
        bins=num_moneyness_bins,
        duplicates="drop",
    )
    working["time_bin"] = pd.cut(
        working["time_to_maturity"],
        bins=num_time_bins,
        duplicates="drop",
    )
    mean_grid = (
        working.groupby(["time_bin", "moneyness_bin"], observed=True)[value_column]
        .mean()
        .unstack("moneyness_bin")
    )
    count_grid = (
        working.groupby(["time_bin", "moneyness_bin"], observed=True)
        .size()
        .unstack("moneyness_bin")
        .fillna(0.0)
    )
    mean_grid.index = [interval.mid for interval in mean_grid.index]
    mean_grid.columns = [interval.mid for interval in mean_grid.columns]
    count_grid.index = mean_grid.index
    count_grid.columns = mean_grid.columns
    return mean_grid.sort_index(), count_grid.sort_index()


def _plot_pair_heatmaps(
    *,
    left_grid: pd.DataFrame,
    right_grid: pd.DataFrame,
    left_title: str,
    right_title: str,
    output_path: Path,
    colorbar_label: str,
    cmap: str = "coolwarm",
    symmetric: bool = True,
) -> None:
    if symmetric:
        vmax = max(
            float(np.nanmax(np.abs(left_grid.to_numpy(dtype=float)))),
            float(np.nanmax(np.abs(right_grid.to_numpy(dtype=float)))),
        )
        vmin = -vmax
    else:
        vmax = max(
            float(np.nanmax(left_grid.to_numpy(dtype=float))),
            float(np.nanmax(right_grid.to_numpy(dtype=float))),
        )
        vmin = 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, grid, title in zip(axes, [left_grid, right_grid], [left_title, right_title]):
        image = axis.imshow(
            grid.to_numpy(dtype=float),
            aspect="auto",
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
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
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label=colorbar_label)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _correction_column_for_analysis(frame: pd.DataFrame, *, analysis_kind: str) -> str:
    if analysis_kind == "implied" and "deep_correction" in frame.columns:
        return "deep_correction"
    return "residual_correction"


@hydra.main(version_base="1.3", config_path="../conf", config_name="main_heatmap_suite")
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

    manifest: dict[str, dict[str, str]] = {}
    for analysis_kind, analysis_dirs in (
        ("explicit", main_paths.analysis_dirs),
        ("implied", main_paths.implied_analysis_dirs),
    ):
        kind_dir = output_root / analysis_kind
        kind_dir.mkdir(parents=True, exist_ok=True)

        mse_frame = pd.read_csv(analysis_dirs["mse"] / "on_policy_feature_frame.csv")
        entropic_frame = pd.read_csv(analysis_dirs["entropic"] / "on_policy_feature_frame.csv")
        mse_correction_column = _correction_column_for_analysis(
            mse_frame,
            analysis_kind=analysis_kind,
        )
        entropic_correction_column = _correction_column_for_analysis(
            entropic_frame,
            analysis_kind=analysis_kind,
        )
        mse_grid, mse_count = _binned_heatmap(
            mse_frame,
            value_column=mse_correction_column,
            num_moneyness_bins=config.num_moneyness_bins,
            num_time_bins=config.num_time_bins,
        )
        ent_grid, ent_count = _binned_heatmap(
            entropic_frame,
            value_column=entropic_correction_column,
            num_moneyness_bins=config.num_moneyness_bins,
            num_time_bins=config.num_time_bins,
        )
        mse_grid.to_csv(kind_dir / "mse_on_policy_heatmap.csv")
        ent_grid.to_csv(kind_dir / "entropic_on_policy_heatmap.csv")
        mse_count.to_csv(kind_dir / "mse_on_policy_counts.csv")
        ent_count.to_csv(kind_dir / "entropic_on_policy_counts.csv")

        _plot_pair_heatmaps(
            left_grid=mse_grid,
            right_grid=ent_grid,
            left_title="MSE on-policy states",
            right_title="Entropic on-policy states",
            output_path=kind_dir / "on_policy_heatmap_pair.png",
            colorbar_label="Mean correction",
        )
        _plot_pair_heatmaps(
            left_grid=mse_count,
            right_grid=ent_count,
            left_title="MSE occupancy",
            right_title="Entropic occupancy",
            output_path=kind_dir / "on_policy_count_pair.png",
            colorbar_label="Count",
            cmap="viridis",
            symmetric=False,
        )

        mse_surface = pd.read_csv(analysis_dirs["mse"] / "on_policy_inventory_surface.csv")
        ent_surface = pd.read_csv(analysis_dirs["entropic"] / "on_policy_inventory_surface.csv")
        mse_surface_correction_column = _correction_column_for_analysis(
            mse_surface,
            analysis_kind=analysis_kind,
        )
        ent_surface_correction_column = _correction_column_for_analysis(
            ent_surface,
            analysis_kind=analysis_kind,
        )
        mse_surface_grid = mse_surface.pivot(
            index="time_to_maturity",
            columns="log_moneyness",
            values=mse_surface_correction_column,
        ).sort_index()
        ent_surface_grid = ent_surface.pivot(
            index="time_to_maturity",
            columns="log_moneyness",
            values=ent_surface_correction_column,
        ).sort_index()
        mse_surface_grid.to_csv(kind_dir / "mse_surface_heatmap.csv")
        ent_surface_grid.to_csv(kind_dir / "entropic_surface_heatmap.csv")
        _plot_pair_heatmaps(
            left_grid=mse_surface_grid,
            right_grid=ent_surface_grid,
            left_title="MSE representative inventory",
            right_title="Entropic representative inventory",
            output_path=kind_dir / "surface_heatmap_pair.png",
            colorbar_label="Correction",
        )
        manifest[analysis_kind] = {"dir": str(kind_dir)}

    (output_root / "heatmap_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(f"Main heatmap suite output dir: {output_root}")


if __name__ == "__main__":
    main()
