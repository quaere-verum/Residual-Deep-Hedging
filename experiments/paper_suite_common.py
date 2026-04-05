from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

from european_put_diagnostics import _load_policy_suite, _load_source_summary
from european_put_mvp import (
    ExperimentConfig,
    _make_control_grid,
    _make_risk_measure,
    _resolve_device,
)
from reshedge.evaluation.benchmark import StateEnricher
from reshedge.execution.hedging_engine import HedgingEngine
from reshedge.risk.base import RiskMeasure


@dataclass(frozen=True, slots=True)
class MainRunPaths:
    suite_dir: Path
    run_dirs: dict[str, Path]
    analysis_dirs: dict[str, Path]
    implied_analysis_dirs: dict[str, Path]


@dataclass(frozen=True, slots=True)
class LoadedRunBundle:
    source_run_dir: Path
    run_config: ExperimentConfig
    initial_cash: float
    source_summary: dict[str, Any]
    device: torch.device
    control_grid: Any
    risk_measure: RiskMeasure
    engines: dict[str, HedgingEngine]
    state_enricher: StateEnricher
    deep_policy: torch.nn.Module
    residual_policy: torch.nn.Module


def resolve_existing_suite_dir(raw: str, *, prefix: str) -> Path:
    if raw:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Suite directory does not exist: {path}")
        return path

    candidates = sorted(
        Path("outputs").glob(f"{prefix}/*/*/suite_manifest.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No suite manifests found under outputs/{prefix}/*/*/suite_manifest.json."
        )
    return candidates[-1].parent.resolve()


def load_main_run_paths(suite_dir: Path) -> MainRunPaths:
    manifest_path = suite_dir / "suite_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Suite manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    run_dirs = {
        "mse": suite_dir / "runs" / "architecture" / "mse" / "64x64x64x64",
        "entropic": suite_dir / "runs" / "architecture" / "entropic" / "64x64x64x64",
    }
    analysis_dirs = {
        objective: Path(path).resolve()
        for objective, path in manifest["main_analysis_dirs"].items()
    }
    implied_analysis_dirs = {
        objective: Path(path).resolve()
        for objective, path in manifest["implied_main_analysis_dirs"].items()
    }
    return MainRunPaths(
        suite_dir=suite_dir.resolve(),
        run_dirs={objective: path.resolve() for objective, path in run_dirs.items()},
        analysis_dirs=analysis_dirs,
        implied_analysis_dirs=implied_analysis_dirs,
    )


def load_run_bundle(
    *,
    source_run_dir: Path,
    device_name: str = "source",
) -> LoadedRunBundle:
    run_config, initial_cash, source_summary = _load_source_summary(source_run_dir)
    resolved_device_name = device_name if device_name != "source" else run_config.device
    device = _resolve_device(resolved_device_name)
    control_grid = _make_control_grid(run_config, device)
    risk_measure = _make_risk_measure(run_config, device=device)
    engines, state_enricher, deep_policy, residual_policy = _load_policy_suite(
        source_run_dir=source_run_dir,
        run_config=run_config,
        initial_cash=initial_cash,
        device=device,
    )
    return LoadedRunBundle(
        source_run_dir=source_run_dir.resolve(),
        run_config=run_config,
        initial_cash=initial_cash,
        source_summary=source_summary,
        device=device,
        control_grid=control_grid,
        risk_measure=risk_measure,
        engines=engines,
        state_enricher=state_enricher,
        deep_policy=deep_policy,
        residual_policy=residual_policy,
    )


def reevaluation_settings(run_config: ExperimentConfig) -> tuple[int, int, int]:
    num_batches = max(int(run_config.reevaluation_num_batches), 1)
    batch_size = int(run_config.reevaluation_batch_size or run_config.eval_batch_size)
    seed_offset = int(run_config.reevaluation_seed_offset)
    return num_batches, batch_size, seed_offset


def load_primary_metrics(run_dir: Path) -> dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    reevaluation_files = sorted(run_dir.glob("reevaluation_pooled_*_summary.json"))
    if reevaluation_files:
        reevaluation = json.loads(reevaluation_files[-1].read_text(encoding="utf-8"))
        return {"source": "reevaluation", "results": reevaluation["results"], "summary": summary}
    return {
        "source": "in_sample",
        "results": {
            name: payload["metrics"] for name, payload in summary["results"].items()
        },
        "summary": summary,
    }


def objective_display_name(objective: str) -> str:
    if objective == "mse":
        return "MSE"
    if objective == "entropic":
        return "Entropic"
    raise ValueError(f"Unknown objective: {objective}")


def run_experiment_command(
    *,
    project_root: Path,
    python_executable: str,
    config_name: str,
    run_dir: Path,
    overrides: list[str],
) -> Path:
    import contract_generalization_sweep as cgs

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"Reusing run: {run_dir}")
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python_executable,
        str(project_root / "experiments" / "european_put_mvp.py"),
        "--config-name",
        config_name,
        f"hydra.run.dir={run_dir.as_posix()}",
        *overrides,
    ]
    cgs._run_command(command=command, cwd=project_root)
    return run_dir


def ensure_residual_mapping_analysis(
    *,
    project_root: Path,
    python_executable: str,
    source_run_dir: Path,
    output_dir: Path,
) -> Path:
    import contract_generalization_sweep as cgs

    return cgs._ensure_residual_mapping_analysis(
        project_root=project_root,
        python_executable=python_executable,
        source_run_dir=source_run_dir,
        analysis_dir=output_dir,
    )


def ensure_implied_residual_mapping_analysis(
    *,
    project_root: Path,
    python_executable: str,
    source_run_dir: Path,
    output_dir: Path,
) -> Path:
    import contract_generalization_sweep as cgs

    summary_path = output_dir / "analysis_summary.json"
    if summary_path.exists():
        print(f"Reusing implied residual mapping analysis: {output_dir}")
        return output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python_executable,
        str(project_root / "experiments" / "implied_residual_mapping_analysis.py"),
        f"hydra.run.dir={output_dir.as_posix()}",
        f"source_run_dir={source_run_dir.as_posix()}",
    ]
    cgs._run_command(command=command, cwd=project_root)
    return output_dir
