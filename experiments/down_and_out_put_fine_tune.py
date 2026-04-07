from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import torch
from tabulate import tabulate

try:
    from down_and_out_put_architecture_robustness import _run_pooled_reevaluation
    from down_and_out_put_diagnostics import (
        _load_policy_suite,
        _load_source_summary,
        _resolve_source_run_dir,
        _save_resolved_config,
    )
    from european_put_mvp import (
        ExperimentConfig,
        _make_model,
        _make_risk_measure,
        _make_control_grid,
        _resolve_device,
        _save_metrics_csv,
        _save_policy_checkpoint,
        _save_training_curves_json,
        _training_kwargs,
    )
except ModuleNotFoundError:
    from experiments.down_and_out_put_architecture_robustness import _run_pooled_reevaluation
    from experiments.down_and_out_put_diagnostics import (
        _load_policy_suite,
        _load_source_summary,
        _resolve_source_run_dir,
        _save_resolved_config,
    )
    from experiments.european_put_mvp import (
        ExperimentConfig,
        _make_model,
        _make_risk_measure,
        _make_control_grid,
        _resolve_device,
        _save_metrics_csv,
        _save_policy_checkpoint,
        _save_training_curves_json,
        _training_kwargs,
    )
from reshedge.evaluation.benchmark import evaluate_policy, train_and_evaluate_policy


VALID_POLICIES = {"deep", "residual"}


@dataclass(frozen=True, slots=True)
class FineTuneConfig:
    source_run_dir: str
    device: str
    policies: tuple[str, ...]
    deep_checkpoint_path: str | None
    residual_checkpoint_path: str | None
    learning_rate: float
    train_iterations: int
    train_batch_size: int | None
    val_batch_size: int | None
    eval_batch_size: int | None
    validate_every: int | None
    early_stopping_patience: int | None
    early_stopping_min_delta: float | None
    early_stopping_warmup: int | None
    lr_patience: int | None
    lr_decay_factor: float | None
    min_learning_rate: float | None
    max_grad_norm: float | None
    reevaluation_num_batches: int | None
    reevaluation_batch_size: int | None
    reevaluation_seed_offset: int | None
    verbose: bool | None


def _config_from_hydra(cfg: DictConfig) -> FineTuneConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_policies = resolved.get("policies", ["deep", "residual"])
    if not isinstance(raw_policies, list) or not raw_policies:
        raise ValueError("policies must be a non-empty list.")
    policies = tuple(str(value) for value in raw_policies)
    invalid = [value for value in policies if value not in VALID_POLICIES]
    if invalid:
        raise ValueError(f"Unsupported policies for fine tuning: {invalid}")
    return FineTuneConfig(
        source_run_dir=str(resolved.get("source_run_dir", "")),
        device=str(resolved.get("device", "source")),
        policies=policies,
        deep_checkpoint_path=(
            None if resolved.get("deep_checkpoint_path") in {None, ""} else str(resolved["deep_checkpoint_path"])
        ),
        residual_checkpoint_path=(
            None
            if resolved.get("residual_checkpoint_path") in {None, ""}
            else str(resolved["residual_checkpoint_path"])
        ),
        learning_rate=float(resolved["learning_rate"]),
        train_iterations=int(resolved["train_iterations"]),
        train_batch_size=(
            None if resolved.get("train_batch_size") is None else int(resolved["train_batch_size"])
        ),
        val_batch_size=(
            None if resolved.get("val_batch_size") is None else int(resolved["val_batch_size"])
        ),
        eval_batch_size=(
            None if resolved.get("eval_batch_size") is None else int(resolved["eval_batch_size"])
        ),
        validate_every=(
            None if resolved.get("validate_every") is None else int(resolved["validate_every"])
        ),
        early_stopping_patience=(
            None
            if resolved.get("early_stopping_patience") is None
            else int(resolved["early_stopping_patience"])
        ),
        early_stopping_min_delta=(
            None
            if resolved.get("early_stopping_min_delta") is None
            else float(resolved["early_stopping_min_delta"])
        ),
        early_stopping_warmup=(
            None
            if resolved.get("early_stopping_warmup") is None
            else int(resolved["early_stopping_warmup"])
        ),
        lr_patience=(
            None if resolved.get("lr_patience") is None else int(resolved["lr_patience"])
        ),
        lr_decay_factor=(
            None
            if resolved.get("lr_decay_factor") is None
            else float(resolved["lr_decay_factor"])
        ),
        min_learning_rate=(
            None
            if resolved.get("min_learning_rate") is None
            else float(resolved["min_learning_rate"])
        ),
        max_grad_norm=(
            None if resolved.get("max_grad_norm") is None else float(resolved["max_grad_norm"])
        ),
        reevaluation_num_batches=(
            None
            if resolved.get("reevaluation_num_batches") is None
            else int(resolved["reevaluation_num_batches"])
        ),
        reevaluation_batch_size=(
            None
            if resolved.get("reevaluation_batch_size") is None
            else int(resolved["reevaluation_batch_size"])
        ),
        reevaluation_seed_offset=(
            None
            if resolved.get("reevaluation_seed_offset") is None
            else int(resolved["reevaluation_seed_offset"])
        ),
        verbose=(
            None if resolved.get("verbose") is None else bool(resolved["verbose"])
        ),
    )


def _checkpoint_path(
    *,
    source_run_dir: Path,
    policy_name: str,
    override_path: str | None,
) -> Path:
    if override_path is None:
        return (source_run_dir / "checkpoints" / f"{policy_name}.pt").resolve()
    return Path(override_path).expanduser().resolve()


def _load_checkpoint_into_policy(
    *,
    policy: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "state_dict" not in payload:
        raise ValueError(f"Checkpoint at {checkpoint_path} does not contain a state_dict.")
    policy.load_state_dict(payload["state_dict"])


def _override_run_config(
    *,
    source_config: ExperimentConfig,
    fine_tune_config: FineTuneConfig,
    device_name: str,
) -> ExperimentConfig:
    overrides: dict[str, Any] = {
        "device": device_name,
        "learning_rate": fine_tune_config.learning_rate,
        "train_iterations": fine_tune_config.train_iterations,
    }
    for field_name in (
        "train_batch_size",
        "val_batch_size",
        "eval_batch_size",
        "validate_every",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "early_stopping_warmup",
        "lr_patience",
        "lr_decay_factor",
        "min_learning_rate",
        "max_grad_norm",
        "reevaluation_num_batches",
        "reevaluation_batch_size",
        "reevaluation_seed_offset",
        "verbose",
    ):
        value = getattr(fine_tune_config, field_name)
        if value is not None:
            overrides[field_name] = value
    overrides["mlflow_run_name"] = (
        None
        if source_config.mlflow_run_name is None
        else f"{source_config.mlflow_run_name}_fine_tune"
    )
    overrides["mlflow_experiment_name"] = f"{source_config.mlflow_experiment_name}_fine_tune"
    return replace(source_config, **overrides)


def _save_summary_json(
    *,
    path: Path,
    source_run_dir: Path,
    source_payload: dict[str, Any],
    fine_tune_config: FineTuneConfig,
    run_config: ExperimentConfig,
    checkpoint_paths: dict[str, str],
    benchmark_results: dict[str, Any],
) -> None:
    payload = {
        "source_run_dir": str(source_run_dir),
        "source_metrics": {
            name: result["metrics"]
            for name, result in source_payload.get("results", {}).items()
        },
        "fine_tune_config": asdict(fine_tune_config),
        "resolved_run_config": asdict(run_config),
        "checkpoint_paths": checkpoint_paths,
        "results": {name: result.to_dict() for name, result in benchmark_results.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="down_and_out_put_fine_tune",
)
def main(cfg: DictConfig) -> None:
    fine_tune_config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(path=output_dir / "resolved_config.yaml", cfg=cfg)

    source_run_dir = _resolve_source_run_dir(fine_tune_config.source_run_dir)
    source_config, initial_cash, benchmark_info, source_payload = _load_source_summary(
        source_run_dir
    )
    device_name = (
        fine_tune_config.device
        if fine_tune_config.device != "source"
        else source_config.device
    )
    run_config = _override_run_config(
        source_config=source_config,
        fine_tune_config=fine_tune_config,
        device_name=device_name,
    )
    device = _resolve_device(run_config.device)
    control_grid = _make_control_grid(run_config, device)
    risk_measure = _make_risk_measure(run_config, device=device)

    engines, _, deep_policy, residual_policy = _load_policy_suite(
        source_run_dir=source_run_dir,
        run_config=run_config,
        benchmark_info=benchmark_info,
        initial_cash=initial_cash,
        device=device,
    )
    checkpoint_paths = {
        "deep": str(
            _checkpoint_path(
                source_run_dir=source_run_dir,
                policy_name="deep",
                override_path=fine_tune_config.deep_checkpoint_path,
            )
        ),
        "residual": str(
            _checkpoint_path(
                source_run_dir=source_run_dir,
                policy_name="residual",
                override_path=fine_tune_config.residual_checkpoint_path,
            )
        ),
    }
    _load_checkpoint_into_policy(
        policy=deep_policy,
        checkpoint_path=Path(checkpoint_paths["deep"]),
        device=device,
    )
    _load_checkpoint_into_policy(
        policy=residual_policy,
        checkpoint_path=Path(checkpoint_paths["residual"]),
        device=device,
    )

    evaluation_model = _make_model(run_config, device)
    product = engines["no_hedge"].product
    master_grid = control_grid.merge(product.get_timegrid())
    evaluation_model.bind(master_grid)
    evaluation_generator = torch.Generator(device=device.type).manual_seed(
        run_config.seed + 10_000
    )
    evaluation_simulation = evaluation_model.simulate(
        batch_size=run_config.eval_batch_size,
        generator=evaluation_generator,
    )

    benchmark_results: dict[str, Any] = {}
    benchmark_results["no_hedge"] = evaluate_policy(
        policy_name="no_hedge",
        engine=engines["no_hedge"],
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )
    benchmark_results["bs_delta"] = evaluate_policy(
        policy_name="bs_delta",
        engine=engines["bs_delta"],
        control_grid=control_grid,
        evaluation_simulation=evaluation_simulation,
        risk_measure=risk_measure,
    )

    policy_lookup = {
        "deep": (deep_policy, engines["deep"]),
        "residual": (residual_policy, engines["residual"]),
    }
    for policy_name in ("deep", "residual"):
        policy, engine = policy_lookup[policy_name]
        if policy_name in fine_tune_config.policies:
            benchmark_results[policy_name] = train_and_evaluate_policy(
                policy_name=policy_name,
                model=_make_model(run_config, device),
                engine=engine,
                control_grid=control_grid,
                risk_measure=risk_measure,
                optimizer=torch.optim.Adam(
                    policy.parameters(),
                    lr=run_config.learning_rate,
                ),
                evaluation_simulation=evaluation_simulation,
                training_kwargs=_training_kwargs(run_config),
            )
        else:
            benchmark_results[policy_name] = evaluate_policy(
                policy_name=policy_name,
                engine=engine,
                control_grid=control_grid,
                evaluation_simulation=evaluation_simulation,
                risk_measure=risk_measure,
            )
        _save_policy_checkpoint(
            path=checkpoints_dir / f"{policy_name}.pt",
            policy_name=policy_name,
            policy=policy,
            config=run_config,
            metrics=benchmark_results[policy_name].metrics.to_dict(),
        )

    _save_metrics_csv(path=output_dir / "metrics.csv", benchmark_results=benchmark_results)
    _save_training_curves_json(
        path=output_dir / "training_curves.json",
        benchmark_results=benchmark_results,
    )
    _save_summary_json(
        path=output_dir / "summary.json",
        source_run_dir=source_run_dir,
        source_payload=source_payload,
        fine_tune_config=fine_tune_config,
        run_config=run_config,
        checkpoint_paths=checkpoint_paths,
        benchmark_results=benchmark_results,
    )

    reevaluation_summary, _ = _run_pooled_reevaluation(
        config=run_config,
        benchmark_config=benchmark_info,
        device=device,
        control_grid=control_grid,
        risk_measure=risk_measure,
        engines=engines,
    )
    if reevaluation_summary is not None:
        pooled_batch_size = int(reevaluation_summary["pooled_batch_size"])
        (output_dir / f"reevaluation_pooled_{pooled_batch_size}_summary.json").write_text(
            json.dumps(reevaluation_summary, indent=2),
            encoding="utf-8",
        )

    comparison_rows: list[dict[str, Any]] = []
    for policy_name in ("deep", "residual"):
        source_metrics = source_payload.get("results", {}).get(policy_name, {}).get("metrics", {})
        fine_metrics = benchmark_results[policy_name].metrics.to_dict()
        comparison_rows.append(
            {
                "policy": policy_name,
                "source_risk": float(source_metrics.get("risk", float("nan"))),
                "fine_tuned_risk": float(fine_metrics["risk"]),
                "risk_change": float(fine_metrics["risk"] - source_metrics.get("risk", float("nan"))),
                "source_turnover": float(source_metrics.get("turnover", float("nan"))),
                "fine_tuned_turnover": float(fine_metrics["turnover"]),
                "source_cost": float(source_metrics.get("mean_transaction_cost", float("nan"))),
                "fine_tuned_cost": float(fine_metrics["mean_transaction_cost"]),
            }
        )
    (output_dir / "comparison_rows.json").write_text(
        json.dumps(comparison_rows, indent=2),
        encoding="utf-8",
    )

    print(f"Source run dir: {source_run_dir}")
    print(f"Policies fine-tuned: {', '.join(fine_tune_config.policies)}")
    print(
        tabulate(
            comparison_rows,
            headers="keys",
            tablefmt="github",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
