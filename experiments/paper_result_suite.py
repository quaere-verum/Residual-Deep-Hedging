from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from tabulate import tabulate

import contract_generalization_sweep as cgs


@dataclass(frozen=True, slots=True)
class PaperSuiteConfig:
    python_executable: str
    mse_config_name: str
    entropic_config_name: str
    main_strike: float
    main_maturity: float
    architectures: tuple[tuple[int, ...], ...]
    main_architecture: tuple[int, ...]
    seed_sweep: tuple[int, ...]
    transaction_costs: tuple[float, ...]
    bs_observation_modes: tuple[str, ...]
    product_maturities: tuple[float, ...]
    product_strikes: tuple[float, ...]
    delta_bucket_edges: tuple[float, ...]
    vega_num_buckets: int
    smoke_enabled: bool
    smoke_architectures: tuple[tuple[int, ...], ...]
    smoke_seed_sweep: tuple[int, ...]
    smoke_transaction_costs: tuple[float, ...]
    smoke_bs_observation_modes: tuple[str, ...]
    smoke_product_maturities: tuple[float, ...]
    smoke_product_strikes: tuple[float, ...]
    smoke_train_iterations: int
    smoke_train_batch_size: int
    smoke_val_batch_size: int
    smoke_eval_batch_size: int
    smoke_validate_every: int
    smoke_early_stopping_patience: int
    smoke_early_stopping_warmup: int
    smoke_lr_patience: int
    smoke_reevaluation_num_batches: int
    smoke_reevaluation_batch_size: int


def _parse_architectures(raw: Any, field_name: str) -> tuple[tuple[int, ...], ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{field_name} must be a list of hidden-size lists.")
    parsed: list[tuple[int, ...]] = []
    for architecture in raw:
        if not isinstance(architecture, list) or not architecture:
            raise ValueError(f"Each {field_name} entry must be a non-empty list.")
        parsed.append(tuple(int(size) for size in architecture))
    return tuple(parsed)


def _config_from_hydra(cfg: DictConfig) -> PaperSuiteConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return PaperSuiteConfig(
        python_executable=str(resolved.get("python_executable", ".venv/Scripts/python.exe")),
        mse_config_name=str(resolved["mse_config_name"]),
        entropic_config_name=str(resolved["entropic_config_name"]),
        main_strike=float(resolved["main_strike"]),
        main_maturity=float(resolved["main_maturity"]),
        architectures=_parse_architectures(resolved["architectures"], "architectures"),
        main_architecture=tuple(int(size) for size in resolved["main_architecture"]),
        seed_sweep=tuple(int(value) for value in resolved["seed_sweep"]),
        transaction_costs=tuple(float(value) for value in resolved["transaction_costs"]),
        bs_observation_modes=tuple(str(value) for value in resolved["bs_observation_modes"]),
        product_maturities=tuple(float(value) for value in resolved["product_maturities"]),
        product_strikes=tuple(float(value) for value in resolved["product_strikes"]),
        delta_bucket_edges=tuple(float(value) for value in resolved["delta_bucket_edges"]),
        vega_num_buckets=int(resolved["vega_num_buckets"]),
        smoke_enabled=bool(resolved.get("smoke_enabled", False)),
        smoke_architectures=_parse_architectures(
            resolved.get("smoke_architectures", []),
            "smoke_architectures",
        ),
        smoke_seed_sweep=tuple(int(value) for value in resolved["smoke_seed_sweep"]),
        smoke_transaction_costs=tuple(float(value) for value in resolved["smoke_transaction_costs"]),
        smoke_bs_observation_modes=tuple(str(value) for value in resolved["smoke_bs_observation_modes"]),
        smoke_product_maturities=tuple(float(value) for value in resolved["smoke_product_maturities"]),
        smoke_product_strikes=tuple(float(value) for value in resolved["smoke_product_strikes"]),
        smoke_train_iterations=int(resolved["smoke_train_iterations"]),
        smoke_train_batch_size=int(resolved["smoke_train_batch_size"]),
        smoke_val_batch_size=int(resolved["smoke_val_batch_size"]),
        smoke_eval_batch_size=int(resolved["smoke_eval_batch_size"]),
        smoke_validate_every=int(resolved["smoke_validate_every"]),
        smoke_early_stopping_patience=int(resolved["smoke_early_stopping_patience"]),
        smoke_early_stopping_warmup=int(resolved["smoke_early_stopping_warmup"]),
        smoke_lr_patience=int(resolved["smoke_lr_patience"]),
        smoke_reevaluation_num_batches=int(resolved["smoke_reevaluation_num_batches"]),
        smoke_reevaluation_batch_size=int(resolved["smoke_reevaluation_batch_size"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _arch_label(architecture: tuple[int, ...]) -> str:
    return "x".join(str(size) for size in architecture)


def _scenario_label(*, maturity: float, strike: float) -> str:
    return f"T{maturity:.2f}_K{strike:.0f}".replace(".", "p")


def _common_smoke_overrides(config: PaperSuiteConfig) -> list[str]:
    return [
        f"train_iterations={config.smoke_train_iterations}",
        f"train_batch_size={config.smoke_train_batch_size}",
        f"val_batch_size={config.smoke_val_batch_size}",
        f"eval_batch_size={config.smoke_eval_batch_size}",
        f"validate_every={config.smoke_validate_every}",
        f"early_stopping_patience={config.smoke_early_stopping_patience}",
        f"early_stopping_warmup={config.smoke_early_stopping_warmup}",
        f"lr_patience={config.smoke_lr_patience}",
        f"reevaluation_num_batches={config.smoke_reevaluation_num_batches}",
        f"reevaluation_batch_size={config.smoke_reevaluation_batch_size}",
        "verbose=false",
    ]


def _ensure_experiment_run(
    *,
    project_root: Path,
    config_name: str,
    python_executable: str,
    run_dir: Path,
    overrides: list[str],
) -> Path:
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


def _ensure_residual_mapping_analysis(
    *,
    project_root: Path,
    python_executable: str,
    source_run_dir: Path,
    output_dir: Path,
) -> Path:
    return cgs._ensure_residual_mapping_analysis(
        project_root=project_root,
        python_executable=python_executable,
        source_run_dir=source_run_dir,
        analysis_dir=output_dir,
    )


def _ensure_implied_residual_mapping_analysis(
    *,
    project_root: Path,
    python_executable: str,
    source_run_dir: Path,
    output_dir: Path,
) -> Path:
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


def _selected_lists(config: PaperSuiteConfig) -> dict[str, Any]:
    if not config.smoke_enabled:
        return {
            "architectures": config.architectures,
            "seed_sweep": config.seed_sweep,
            "transaction_costs": config.transaction_costs,
            "bs_observation_modes": config.bs_observation_modes,
            "product_maturities": config.product_maturities,
            "product_strikes": config.product_strikes,
            "smoke_overrides": [],
        }
    return {
        "architectures": config.smoke_architectures,
        "seed_sweep": config.smoke_seed_sweep,
        "transaction_costs": config.smoke_transaction_costs,
        "bs_observation_modes": config.smoke_bs_observation_modes,
        "product_maturities": config.smoke_product_maturities,
        "product_strikes": config.smoke_product_strikes,
        "smoke_overrides": _common_smoke_overrides(config),
    }


def _summarize_runs(run_records: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in run_records:
        metrics_bundle = cgs._load_primary_metrics(Path(record["run_dir"]))
        results = metrics_bundle["results"]
        bs_risk = float(results["bs_delta"]["risk"])
        for policy_name in ("bs_delta", "deep", "residual"):
            metrics = results[policy_name]
            rows.append(
                {
                    **{k: v for k, v in record.items() if k != "run_dir"},
                    "metric_source": metrics_bundle["source"],
                    "policy_name": policy_name,
                    "risk": float(metrics["risk"]),
                    "turnover": float(metrics["turnover"]),
                    "mean_transaction_cost": float(metrics["mean_transaction_cost"]),
                    "improvement_vs_bs": bs_risk - float(metrics["risk"]),
                }
            )
    return pd.DataFrame(rows)


@hydra.main(version_base="1.3", config_path="../conf", config_name="paper_result_suite")
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_root = Path(HydraConfig.get().runtime.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_root / "resolved_config.yaml", cfg=cfg)

    project_root = Path(__file__).resolve().parents[1]
    python_executable = str((project_root / config.python_executable).resolve()) if not Path(config.python_executable).is_absolute() else config.python_executable
    selected = _selected_lists(config)
    smoke_overrides: list[str] = selected["smoke_overrides"]

    run_records: list[dict[str, Any]] = []
    main_analysis_dirs: dict[str, Path] = {}
    implied_main_analysis_dirs: dict[str, Path] = {}
    cost_analysis_dirs: dict[str, dict[float, Path]] = {"mse": {}, "entropic": {}}
    implied_cost_analysis_dirs: dict[str, dict[float, Path]] = {"mse": {}, "entropic": {}}

    # Architecture sweep
    for objective, config_name in (("mse", config.mse_config_name), ("entropic", config.entropic_config_name)):
        for architecture in selected["architectures"]:
            arch_label = _arch_label(architecture)
            run_dir = _ensure_experiment_run(
                project_root=project_root,
                config_name=config_name,
                python_executable=python_executable,
                run_dir=output_root / "runs" / "architecture" / objective / arch_label,
                overrides=[
                    f"strike={config.main_strike}",
                    f"maturity={config.main_maturity}",
                    f"hidden_sizes=[{','.join(str(size) for size in architecture)}]",
                    "seed=42",
                    "transaction_cost_rate=0.001",
                    "bs_observation_mode=market_implied",
                    *smoke_overrides,
                ],
            )
            run_records.append(
                {
                    "group": "architecture",
                    "objective": objective.capitalize() if objective != "mse" else "MSE",
                    "label": arch_label,
                    "seed": 42,
                    "strike": config.main_strike,
                    "maturity": config.main_maturity,
                    "transaction_cost_rate": 0.001,
                    "bs_observation_mode": "market_implied",
                    "run_dir": str(run_dir),
                }
            )
            if tuple(architecture) == tuple(config.main_architecture):
                analysis_dir = _ensure_residual_mapping_analysis(
                    project_root=project_root,
                    python_executable=python_executable,
                    source_run_dir=run_dir,
                    output_dir=output_root / "analysis" / "main" / objective,
                )
                main_analysis_dirs[objective] = analysis_dir
                implied_analysis_dir = _ensure_implied_residual_mapping_analysis(
                    project_root=project_root,
                    python_executable=python_executable,
                    source_run_dir=run_dir,
                    output_dir=output_root / "analysis" / "implied" / "main" / objective,
                )
                implied_main_analysis_dirs[objective] = implied_analysis_dir

    # Seed sweep for main architecture
    main_arch_label = _arch_label(config.main_architecture)
    for objective, config_name in (("mse", config.mse_config_name), ("entropic", config.entropic_config_name)):
        for seed in selected["seed_sweep"]:
            if seed == 42:
                run_dir = output_root / "runs" / "architecture" / objective / main_arch_label
            else:
                run_dir = _ensure_experiment_run(
                    project_root=project_root,
                    config_name=config_name,
                    python_executable=python_executable,
                    run_dir=output_root / "runs" / "seeds" / objective / f"seed_{seed}_{main_arch_label}",
                    overrides=[
                        f"strike={config.main_strike}",
                        f"maturity={config.main_maturity}",
                        f"hidden_sizes=[{','.join(str(size) for size in config.main_architecture)}]",
                        f"seed={seed}",
                        "transaction_cost_rate=0.001",
                        "bs_observation_mode=market_implied",
                        *smoke_overrides,
                    ],
                )
            run_records.append(
                {
                    "group": "seed",
                    "objective": objective.capitalize() if objective != "mse" else "MSE",
                    "label": f"seed_{seed}",
                    "seed": seed,
                    "strike": config.main_strike,
                    "maturity": config.main_maturity,
                    "transaction_cost_rate": 0.001,
                    "bs_observation_mode": "market_implied",
                    "run_dir": str(run_dir),
                }
            )

    # Transaction-cost ablation
    for objective, config_name in (("mse", config.mse_config_name), ("entropic", config.entropic_config_name)):
        for transaction_cost_rate in selected["transaction_costs"]:
            if abs(transaction_cost_rate - 0.001) < 1e-12:
                run_dir = output_root / "runs" / "architecture" / objective / main_arch_label
            else:
                cost_label = str(transaction_cost_rate).replace(".", "p")
                run_dir = _ensure_experiment_run(
                    project_root=project_root,
                    config_name=config_name,
                    python_executable=python_executable,
                    run_dir=output_root / "runs" / "transaction_cost" / objective / f"tcost_{cost_label}_{main_arch_label}",
                    overrides=[
                        f"strike={config.main_strike}",
                        f"maturity={config.main_maturity}",
                        f"hidden_sizes=[{','.join(str(size) for size in config.main_architecture)}]",
                        "seed=42",
                        f"transaction_cost_rate={transaction_cost_rate}",
                        "bs_observation_mode=market_implied",
                        *smoke_overrides,
                    ],
                )
            analysis_dir = _ensure_residual_mapping_analysis(
                project_root=project_root,
                python_executable=python_executable,
                source_run_dir=run_dir,
                output_dir=(
                    output_root / "analysis" / "main" / objective
                    if abs(transaction_cost_rate - 0.001) < 1e-12
                    else output_root / "analysis" / "transaction_cost" / objective / cost_label
                ),
            )
            cost_analysis_dirs[objective][transaction_cost_rate] = analysis_dir
            implied_analysis_dir = _ensure_implied_residual_mapping_analysis(
                project_root=project_root,
                python_executable=python_executable,
                source_run_dir=run_dir,
                output_dir=(
                    output_root / "analysis" / "implied" / "main" / objective
                    if abs(transaction_cost_rate - 0.001) < 1e-12
                    else output_root
                    / "analysis"
                    / "implied"
                    / "transaction_cost"
                    / objective
                    / cost_label
                ),
            )
            implied_cost_analysis_dirs[objective][transaction_cost_rate] = implied_analysis_dir
            run_records.append(
                {
                    "group": "transaction_cost",
                    "objective": objective.capitalize() if objective != "mse" else "MSE",
                    "label": f"tcost_{transaction_cost_rate}",
                    "seed": 42,
                    "strike": config.main_strike,
                    "maturity": config.main_maturity,
                    "transaction_cost_rate": transaction_cost_rate,
                    "bs_observation_mode": "market_implied",
                    "run_dir": str(run_dir),
                }
            )

    # Benchmark observation ablation
    benchmark_analysis_dirs: dict[str, dict[str, Path]] = {"mse": {}, "entropic": {}}
    implied_benchmark_analysis_dirs: dict[str, dict[str, Path]] = {"mse": {}, "entropic": {}}
    for objective, config_name in (("mse", config.mse_config_name), ("entropic", config.entropic_config_name)):
        for mode in selected["bs_observation_modes"]:
            if mode == "market_implied":
                run_dir = output_root / "runs" / "architecture" / objective / main_arch_label
                analysis_dir = main_analysis_dirs[objective]
                implied_analysis_dir = implied_main_analysis_dirs[objective]
            else:
                run_dir = _ensure_experiment_run(
                    project_root=project_root,
                    config_name=config_name,
                    python_executable=python_executable,
                    run_dir=output_root / "runs" / "benchmark_observation" / objective / f"{mode}_{main_arch_label}",
                    overrides=[
                        f"strike={config.main_strike}",
                        f"maturity={config.main_maturity}",
                        f"hidden_sizes=[{','.join(str(size) for size in config.main_architecture)}]",
                        "seed=42",
                        "transaction_cost_rate=0.001",
                        f"bs_observation_mode={mode}",
                        *smoke_overrides,
                    ],
                )
                analysis_dir = _ensure_residual_mapping_analysis(
                    project_root=project_root,
                    python_executable=python_executable,
                    source_run_dir=run_dir,
                    output_dir=output_root / "analysis" / "benchmark_observation" / objective / mode,
                )
                implied_analysis_dir = _ensure_implied_residual_mapping_analysis(
                    project_root=project_root,
                    python_executable=python_executable,
                    source_run_dir=run_dir,
                    output_dir=output_root
                    / "analysis"
                    / "implied"
                    / "benchmark_observation"
                    / objective
                    / mode,
                )
            benchmark_analysis_dirs[objective][mode] = analysis_dir
            implied_benchmark_analysis_dirs[objective][mode] = implied_analysis_dir
            run_records.append(
                {
                    "group": "benchmark_observation",
                    "objective": objective.capitalize() if objective != "mse" else "MSE",
                    "label": mode,
                    "seed": 42,
                    "strike": config.main_strike,
                    "maturity": config.main_maturity,
                    "transaction_cost_rate": 0.001,
                    "bs_observation_mode": mode,
                    "run_dir": str(run_dir),
                }
            )

    # Main objective comparison bundle
    cgs._create_objective_comparison_bundle(
        output_dir=output_root / "comparison" / "objective_main",
        left_analysis_dir=main_analysis_dirs["mse"],
        right_analysis_dir=main_analysis_dirs["entropic"],
    )
    cgs._create_practitioner_bundle(
        output_dir=output_root / "comparison" / "objective_main_practitioner",
        left_analysis_dir=main_analysis_dirs["mse"],
        right_analysis_dir=main_analysis_dirs["entropic"],
        delta_bucket_edges=config.delta_bucket_edges,
        vega_num_buckets=config.vega_num_buckets,
    )
    cgs._create_objective_comparison_bundle(
        output_dir=output_root / "comparison" / "implied" / "objective_main",
        left_analysis_dir=implied_main_analysis_dirs["mse"],
        right_analysis_dir=implied_main_analysis_dirs["entropic"],
    )
    cgs._create_practitioner_bundle(
        output_dir=output_root / "comparison" / "implied" / "objective_main_practitioner",
        left_analysis_dir=implied_main_analysis_dirs["mse"],
        right_analysis_dir=implied_main_analysis_dirs["entropic"],
        delta_bucket_edges=config.delta_bucket_edges,
        vega_num_buckets=config.vega_num_buckets,
    )

    # Benchmark comparison bundles
    for objective in ("mse", "entropic"):
        cgs._create_objective_comparison_bundle(
            output_dir=output_root / "comparison" / f"transaction_cost_{objective}",
            left_analysis_dir=cost_analysis_dirs[objective][0.001],
            right_analysis_dir=cost_analysis_dirs[objective][0.005],
            left_label="low cost",
            right_label="high cost",
        )
        cgs._create_practitioner_bundle(
            output_dir=output_root / "comparison" / f"transaction_cost_{objective}_practitioner",
            left_analysis_dir=cost_analysis_dirs[objective][0.001],
            right_analysis_dir=cost_analysis_dirs[objective][0.005],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
            left_label="low cost",
            right_label="high cost",
        )
        cgs._create_objective_comparison_bundle(
            output_dir=output_root / "comparison" / "implied" / f"transaction_cost_{objective}",
            left_analysis_dir=implied_cost_analysis_dirs[objective][0.001],
            right_analysis_dir=implied_cost_analysis_dirs[objective][0.005],
            left_label="low cost",
            right_label="high cost",
        )
        cgs._create_practitioner_bundle(
            output_dir=output_root / "comparison" / "implied" / f"transaction_cost_{objective}_practitioner",
            left_analysis_dir=implied_cost_analysis_dirs[objective][0.001],
            right_analysis_dir=implied_cost_analysis_dirs[objective][0.005],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
            left_label="low cost",
            right_label="high cost",
        )
        cgs._create_objective_comparison_bundle(
            output_dir=output_root / "comparison" / f"benchmark_{objective}",
            left_analysis_dir=benchmark_analysis_dirs[objective]["market_implied"],
            right_analysis_dir=benchmark_analysis_dirs[objective]["constant_initial_implied_vol"],
            left_label="market-implied",
            right_label="constant initial implied vol",
        )
        cgs._create_practitioner_bundle(
            output_dir=output_root / "comparison" / f"benchmark_{objective}_practitioner",
            left_analysis_dir=benchmark_analysis_dirs[objective]["market_implied"],
            right_analysis_dir=benchmark_analysis_dirs[objective]["constant_initial_implied_vol"],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
            left_label="market-implied",
            right_label="constant initial implied vol",
        )
        cgs._create_objective_comparison_bundle(
            output_dir=output_root / "comparison" / "implied" / f"benchmark_{objective}",
            left_analysis_dir=implied_benchmark_analysis_dirs[objective]["market_implied"],
            right_analysis_dir=implied_benchmark_analysis_dirs[objective]["constant_initial_implied_vol"],
            left_label="market-implied",
            right_label="constant initial implied vol",
        )
        cgs._create_practitioner_bundle(
            output_dir=output_root / "comparison" / "implied" / f"benchmark_{objective}_practitioner",
            left_analysis_dir=implied_benchmark_analysis_dirs[objective]["market_implied"],
            right_analysis_dir=implied_benchmark_analysis_dirs[objective]["constant_initial_implied_vol"],
            delta_bucket_edges=config.delta_bucket_edges,
            vega_num_buckets=config.vega_num_buckets,
            left_label="market-implied",
            right_label="constant initial implied vol",
        )

    # Product sweep with analyses and per-contract bundles
    product_records: list[dict[str, Any]] = []
    for maturity in selected["product_maturities"]:
        for strike in selected["product_strikes"]:
            scenario_label = _scenario_label(maturity=maturity, strike=strike)
            for objective, config_name in (("mse", config.mse_config_name), ("entropic", config.entropic_config_name)):
                if (
                    abs(strike - config.main_strike) < 1e-12
                    and abs(maturity - config.main_maturity) < 1e-12
                ):
                    run_dir = output_root / "runs" / "architecture" / objective / main_arch_label
                    analysis_dir = main_analysis_dirs[objective]
                    implied_analysis_dir = implied_main_analysis_dirs[objective]
                else:
                    run_dir = _ensure_experiment_run(
                        project_root=project_root,
                        config_name=config_name,
                        python_executable=python_executable,
                        run_dir=output_root / "runs" / "product" / objective / scenario_label,
                        overrides=[
                            f"strike={strike}",
                            f"maturity={maturity}",
                            f"hidden_sizes=[{','.join(str(size) for size in config.main_architecture)}]",
                            "seed=42",
                            "transaction_cost_rate=0.001",
                            "bs_observation_mode=market_implied",
                            *smoke_overrides,
                        ],
                    )
                    analysis_dir = _ensure_residual_mapping_analysis(
                        project_root=project_root,
                        python_executable=python_executable,
                        source_run_dir=run_dir,
                        output_dir=output_root / "analysis" / "product" / objective / scenario_label,
                    )
                    implied_analysis_dir = _ensure_implied_residual_mapping_analysis(
                        project_root=project_root,
                        python_executable=python_executable,
                        source_run_dir=run_dir,
                        output_dir=output_root
                        / "analysis"
                        / "implied"
                        / "product"
                        / objective
                        / scenario_label,
                    )
                product_records.append(
                    {
                        "scenario_label": scenario_label,
                        "objective": objective,
                        "strike": strike,
                        "maturity": maturity,
                        "run_dir": str(run_dir),
                        "analysis_dir": str(analysis_dir),
                        "implied_analysis_dir": str(implied_analysis_dir),
                    }
                )
            per_scenario = [item for item in product_records if item["scenario_label"] == scenario_label]
            objective_to_analysis = {item["objective"]: Path(item["analysis_dir"]) for item in per_scenario}
            objective_to_implied_analysis = {
                item["objective"]: Path(item["implied_analysis_dir"]) for item in per_scenario
            }
            cgs._create_objective_comparison_bundle(
                output_dir=output_root / "comparison" / "product_objective" / scenario_label,
                left_analysis_dir=objective_to_analysis["mse"],
                right_analysis_dir=objective_to_analysis["entropic"],
            )
            cgs._create_practitioner_bundle(
                output_dir=output_root / "comparison" / "product_practitioner" / scenario_label,
                left_analysis_dir=objective_to_analysis["mse"],
                right_analysis_dir=objective_to_analysis["entropic"],
                delta_bucket_edges=config.delta_bucket_edges,
                vega_num_buckets=config.vega_num_buckets,
            )
            cgs._create_objective_comparison_bundle(
                output_dir=output_root / "comparison" / "implied" / "product_objective" / scenario_label,
                left_analysis_dir=objective_to_implied_analysis["mse"],
                right_analysis_dir=objective_to_implied_analysis["entropic"],
            )
            cgs._create_practitioner_bundle(
                output_dir=output_root / "comparison" / "implied" / "product_practitioner" / scenario_label,
                left_analysis_dir=objective_to_implied_analysis["mse"],
                right_analysis_dir=objective_to_implied_analysis["entropic"],
                delta_bucket_edges=config.delta_bucket_edges,
                vega_num_buckets=config.vega_num_buckets,
            )

    performance_summary = _summarize_runs(run_records)
    performance_summary.to_csv(output_root / "suite_performance_summary.csv", index=False)

    product_performance_summary = _summarize_runs(
        [
            {
                "group": "product",
                "objective": item["objective"].capitalize() if item["objective"] != "mse" else "MSE",
                "label": item["scenario_label"],
                "seed": 42,
                "strike": item["strike"],
                "maturity": item["maturity"],
                "transaction_cost_rate": 0.001,
                "bs_observation_mode": "market_implied",
                "run_dir": item["run_dir"],
            }
            for item in product_records
        ]
    )
    product_performance_summary.to_csv(output_root / "product_performance_summary.csv", index=False)

    manifest = {
        "main_analysis_dirs": {key: str(value) for key, value in main_analysis_dirs.items()},
        "implied_main_analysis_dirs": {
            key: str(value) for key, value in implied_main_analysis_dirs.items()
        },
        "cost_analysis_dirs": {
            objective: {str(cost): str(path) for cost, path in paths.items()}
            for objective, paths in cost_analysis_dirs.items()
        },
        "implied_cost_analysis_dirs": {
            objective: {str(cost): str(path) for cost, path in paths.items()}
            for objective, paths in implied_cost_analysis_dirs.items()
        },
        "benchmark_analysis_dirs": {
            objective: {mode: str(path) for mode, path in paths.items()}
            for objective, paths in benchmark_analysis_dirs.items()
        },
        "implied_benchmark_analysis_dirs": {
            objective: {mode: str(path) for mode, path in paths.items()}
            for objective, paths in implied_benchmark_analysis_dirs.items()
        },
        "product_records": product_records,
    }
    (output_root / "suite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    display = (
        performance_summary[
            (performance_summary["group"] == "architecture")
            & (performance_summary["policy_name"].isin(["deep", "residual"]))
        ]
        .pivot_table(
            index=["objective", "label"],
            columns="policy_name",
            values="improvement_vs_bs",
        )
        .reset_index()
    )
    print()
    print(f"Paper result suite output dir: {output_root}")
    print()
    print("Architecture sweep (improvement vs BS):")
    print(tabulate(display.to_dict(orient="records"), headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
