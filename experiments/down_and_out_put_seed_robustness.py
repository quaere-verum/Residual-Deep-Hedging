from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from tabulate import tabulate

try:
    from down_and_out_put_architecture_robustness import (
        _config_from_hydra as _barrier_config_from_hydra,
        _evaluate_architecture,
        _save_resolved_config,
    )
except ModuleNotFoundError:
    from experiments.down_and_out_put_architecture_robustness import (
        _config_from_hydra as _barrier_config_from_hydra,
        _evaluate_architecture,
        _save_resolved_config,
    )


@dataclass(frozen=True, slots=True)
class DownAndOutSeedConfig:
    objectives: tuple[str, ...]
    seeds: tuple[int, ...]
    architecture: tuple[int, ...]


def _parse_architecture(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("architecture must be a non-empty list of hidden sizes.")
    return tuple(int(size) for size in raw)


def _config_from_hydra(cfg: DictConfig) -> DownAndOutSeedConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_objectives = resolved.get("objectives", ["mse", "entropic"])
    if not isinstance(raw_objectives, list) or not raw_objectives:
        raise ValueError("objectives must be a non-empty list.")
    objectives = tuple(str(value) for value in raw_objectives)
    if any(value not in {"mse", "entropic"} for value in objectives):
        raise ValueError("objectives must be drawn from {'mse', 'entropic'}.")

    raw_seeds = resolved.get("seeds", [])
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ValueError("seeds must be a non-empty list.")
    return DownAndOutSeedConfig(
        objectives=objectives,
        seeds=tuple(int(value) for value in raw_seeds),
        architecture=_parse_architecture(resolved["architecture"]),
    )


def _cfg_for_seed_and_objective(
    cfg: DictConfig,
    *,
    seed: int,
    objective: str,
    architecture: tuple[int, ...],
) -> DictConfig:
    payload = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(payload, dict)
    payload["seed"] = int(seed)
    payload["objective"] = objective
    payload["architectures"] = [list(architecture)]
    payload["architecture"] = list(architecture)
    payload["hidden_sizes"] = list(architecture)
    payload["mlflow_run_name"] = f"{objective}_seed_{seed}_{'x'.join(str(size) for size in architecture)}"
    return OmegaConf.create(payload)


def _summarize_seed_results(summary_frame: pd.DataFrame) -> pd.DataFrame:
    grouped = summary_frame.groupby("objective", as_index=False)
    return grouped.agg(
        n_seeds=("seed", "nunique"),
        mean_bs_risk=("bs_risk", "mean"),
        std_bs_risk=("bs_risk", "std"),
        mean_deep_risk=("deep_risk", "mean"),
        std_deep_risk=("deep_risk", "std"),
        mean_residual_risk=("residual_risk", "mean"),
        std_residual_risk=("residual_risk", "std"),
        mean_residual_minus_deep_risk=("residual_minus_deep_risk", "mean"),
        std_residual_minus_deep_risk=("residual_minus_deep_risk", "std"),
        residual_win_rate=("residual_beats_deep", "mean"),
        mean_deep_turnover=("deep_turnover", "mean"),
        mean_residual_turnover=("residual_turnover", "mean"),
        mean_deep_cost=("deep_cost", "mean"),
        mean_residual_cost=("residual_cost", "mean"),
    )


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="down_and_out_put_seed_robustness",
)
def main(cfg: DictConfig) -> None:
    seed_config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)
    project_root = Path(__file__).resolve().parents[1]

    arch_label = "x".join(str(size) for size in seed_config.architecture)
    summary_rows: list[dict[str, Any]] = []
    for objective in seed_config.objectives:
        for seed in seed_config.seeds:
            seed_cfg = _cfg_for_seed_and_objective(
                cfg,
                seed=seed,
                objective=objective,
                architecture=seed_config.architecture,
            )
            benchmark_config = _barrier_config_from_hydra(seed_cfg)
            run_dir = (
                output_root
                / "runs"
                / objective
                / "seeds"
                / f"seed_{seed}_{arch_label}"
            )
            row = _evaluate_architecture(
                cfg=seed_cfg,
                benchmark_config=benchmark_config,
                objective=objective,
                architecture=seed_config.architecture,
                output_dir=run_dir,
                project_root=project_root,
            )
            row["seed"] = seed
            row["residual_beats_deep"] = float(row["residual_minus_deep_risk"] < 0.0)
            summary_rows.append(row)
            print("", flush=True)

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output_root / "seed_robustness_summary.csv", index=False)
    aggregate_frame = _summarize_seed_results(summary_frame)
    aggregate_frame.to_csv(output_root / "seed_robustness_aggregate.csv", index=False)

    print(f"Down-and-out seed robustness output dir: {output_root}")
    print()
    print(
        tabulate(
            summary_frame.to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )
    print()
    print(
        tabulate(
            aggregate_frame.to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
