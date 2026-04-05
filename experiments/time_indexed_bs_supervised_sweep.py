from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import random
import time
from typing import Any, Literal

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
import mlflow
from omegaconf import DictConfig, OmegaConf
import torch
from tabulate import tabulate

from reshedge.evaluation.benchmark import (
    make_heston_market_implied_black_scholes_state_enricher,
)
from reshedge.markets.heston import HestonModel, HestonSimulationParameters
from reshedge.policies.deep_policy import DeepPolicy, TimeIndexedDeepPolicy
from reshedge.policies.features import StateFeatureBuilder
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.simulation.simulation_state import SimulationState
from reshedge.training.pretraining import PretrainingSummary

PolicyArchitecture = Literal["shared", "time_indexed"]


@dataclass(frozen=True, slots=True)
class SweepConfig:
    seed: int
    device: str
    spot: float
    strike: float
    maturity: float
    outer_mu: float
    outer_v0: float
    outer_kappa: float
    outer_theta: float
    outer_vol_of_vol: float
    outer_rho: float
    market_kappa: float
    market_theta: float
    market_vol_of_vol: float
    market_rho: float
    bs_reference_vol: float
    architectures: tuple[tuple[int, ...], ...]
    train_paths: int
    val_paths: int
    holdout_paths: int
    train_iterations: int
    learning_rate: float
    validate_every: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    early_stopping_warmup: int
    lr_decay_factor: float
    lr_patience: int
    min_learning_rate: float
    max_grad_norm: float | None
    verbose: bool
    train_seed_offset: int
    val_seed_offset: int
    holdout_seed_offset: int
    mlflow_experiment_name: str
    mlflow_tracking_uri: str | None
    mlflow_run_name: str | None
    annual_hedge_frequency: int | None = None
    n_hedge_dates: int | None = None

    @property
    def resolved_n_hedge_dates(self) -> int:
        if self.n_hedge_dates is not None:
            if self.n_hedge_dates <= 0:
                raise ValueError("n_hedge_dates must be strictly positive.")
            return self.n_hedge_dates
        if self.annual_hedge_frequency is None:
            raise ValueError(
                "Either annual_hedge_frequency or n_hedge_dates must be provided."
            )
        resolved = int(self.maturity * self.annual_hedge_frequency)
        if resolved <= 0:
            raise ValueError(
                "int(maturity * annual_hedge_frequency) must be strictly positive."
            )
        return resolved


@dataclass(frozen=True, slots=True)
class CachedSupervisedDataset:
    features_by_time: tuple[torch.Tensor, ...]
    targets_by_time: tuple[torch.Tensor, ...]
    decision_times: torch.Tensor


@dataclass(frozen=True, slots=True)
class ArchitectureResult:
    label: str
    policy_architecture: PolicyArchitecture
    hidden_sizes: tuple[int, ...]
    pretraining_summary: PretrainingSummary
    holdout_mse: float
    holdout_rmse: float
    holdout_mae: float
    holdout_abs_error_q95: float
    holdout_abs_error_q99: float
    holdout_max_abs_error: float
    mean_per_timestep_rmse: float
    worst_per_timestep_rmse: float
    worst_timestep_index: int

    def to_row(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "policy_architecture": self.policy_architecture,
            "hidden_sizes": json.dumps(list(self.hidden_sizes)),
            "holdout_mse": self.holdout_mse,
            "holdout_rmse": self.holdout_rmse,
            "holdout_mae": self.holdout_mae,
            "holdout_abs_error_q95": self.holdout_abs_error_q95,
            "holdout_abs_error_q99": self.holdout_abs_error_q99,
            "holdout_max_abs_error": self.holdout_max_abs_error,
            "mean_per_timestep_rmse": self.mean_per_timestep_rmse,
            "worst_per_timestep_rmse": self.worst_per_timestep_rmse,
            "worst_timestep_index": self.worst_timestep_index,
            "best_val_loss": self.pretraining_summary.best_val_loss,
            "best_iteration": self.pretraining_summary.best_iteration,
            "stopped_early": self.pretraining_summary.stopped_early,
            "stop_reason": self.pretraining_summary.stop_reason,
            "elapsed_seconds": self.pretraining_summary.elapsed_seconds,
        }


def _config_from_hydra(cfg: DictConfig) -> SweepConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    architectures = resolved.get("architectures", [])
    if not isinstance(architectures, list) or not architectures:
        raise ValueError("architectures must be a non-empty list of hidden-size lists.")
    parsed_architectures: list[tuple[int, ...]] = []
    for architecture in architectures:
        if not isinstance(architecture, list) or not architecture:
            raise ValueError("Each architecture must be a non-empty list of hidden sizes.")
        parsed_architectures.append(tuple(int(size) for size in architecture))

    annual_hedge_frequency_raw = resolved.get("annual_hedge_frequency")
    n_hedge_dates_raw = resolved.get("n_hedge_dates")
    if annual_hedge_frequency_raw is None and n_hedge_dates_raw is None:
        raise ValueError(
            "Either annual_hedge_frequency or n_hedge_dates must be provided."
        )
    annual_hedge_frequency = (
        None
        if annual_hedge_frequency_raw is None
        else int(annual_hedge_frequency_raw)
    )
    if annual_hedge_frequency is not None and annual_hedge_frequency <= 0:
        raise ValueError("annual_hedge_frequency must be strictly positive.")
    n_hedge_dates = None if n_hedge_dates_raw is None else int(n_hedge_dates_raw)
    if n_hedge_dates is not None and n_hedge_dates <= 0:
        raise ValueError("n_hedge_dates must be strictly positive.")
    if annual_hedge_frequency is None and n_hedge_dates is not None:
        maturity = float(resolved["maturity"])
        annual_hedge_frequency = max(int(round(n_hedge_dates / max(maturity, 1e-12))), 1)

    return SweepConfig(
        seed=int(resolved["seed"]),
        device=str(resolved["device"]),
        spot=float(resolved["spot"]),
        strike=float(resolved["strike"]),
        maturity=float(resolved["maturity"]),
        outer_mu=float(resolved["outer_mu"]),
        outer_v0=float(resolved["outer_v0"]),
        outer_kappa=float(resolved["outer_kappa"]),
        outer_theta=float(resolved["outer_theta"]),
        outer_vol_of_vol=float(resolved["outer_vol_of_vol"]),
        outer_rho=float(resolved["outer_rho"]),
        market_kappa=float(resolved["market_kappa"]),
        market_theta=float(resolved["market_theta"]),
        market_vol_of_vol=float(resolved["market_vol_of_vol"]),
        market_rho=float(resolved["market_rho"]),
        bs_reference_vol=float(resolved["bs_reference_vol"]),
        architectures=tuple(parsed_architectures),
        train_paths=int(resolved["train_paths"]),
        val_paths=int(resolved["val_paths"]),
        holdout_paths=int(resolved["holdout_paths"]),
        train_iterations=int(resolved["train_iterations"]),
        learning_rate=float(resolved["learning_rate"]),
        validate_every=int(resolved["validate_every"]),
        early_stopping_patience=int(resolved["early_stopping_patience"]),
        early_stopping_min_delta=float(resolved["early_stopping_min_delta"]),
        early_stopping_warmup=int(resolved["early_stopping_warmup"]),
        lr_decay_factor=float(resolved["lr_decay_factor"]),
        lr_patience=int(resolved["lr_patience"]),
        min_learning_rate=float(resolved["min_learning_rate"]),
        max_grad_norm=(
            None
            if resolved.get("max_grad_norm") is None
            else float(resolved["max_grad_norm"])
        ),
        verbose=bool(resolved["verbose"]),
        train_seed_offset=int(resolved["train_seed_offset"]),
        val_seed_offset=int(resolved["val_seed_offset"]),
        holdout_seed_offset=int(resolved["holdout_seed_offset"]),
        mlflow_experiment_name=str(resolved["mlflow_experiment_name"]),
        mlflow_tracking_uri=(
            None
            if resolved.get("mlflow_tracking_uri") in {None, ""}
            else str(resolved["mlflow_tracking_uri"])
        ),
        mlflow_run_name=(
            None
            if resolved.get("mlflow_run_name") in {None, ""}
            else str(resolved["mlflow_run_name"])
        ),
        annual_hedge_frequency=annual_hedge_frequency,
        n_hedge_dates=(n_hedge_dates if annual_hedge_frequency_raw is None else None),
    )


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_model(config: SweepConfig, device: torch.device) -> HestonModel:
    return HestonModel(
        HestonSimulationParameters(
            s0=config.spot,
            v0=config.outer_v0,
            mu=config.outer_mu,
            kappa=config.outer_kappa,
            theta=config.outer_theta,
            vol_of_vol=config.outer_vol_of_vol,
            rho=config.outer_rho,
        )
    ).to(device)


def _make_market_pricer(config: SweepConfig, device: torch.device) -> HestonPricer:
    return HestonPricer(
        HestonPricingParameters(
            kappa=config.market_kappa,
            theta=config.market_theta,
            vol_of_vol=config.market_vol_of_vol,
            rho=config.market_rho,
        )
    ).to(device)


def _make_black_scholes_pricer(
    config: SweepConfig,
    device: torch.device,
) -> BlackScholesPricer:
    return BlackScholesPricer(
        volatility=config.bs_reference_vol,
        risk_free_rate=0.0,
    ).to(device)


def _make_control_grid(config: SweepConfig, device: torch.device) -> SimulationGrid:
    time_grid = torch.linspace(
        0.0,
        config.maturity,
        config.resolved_n_hedge_dates + 1,
        device=device,
        dtype=torch.float32,
    )[:-1]
    return SimulationGrid(time_grid=time_grid)


def _make_feature_builder(
    config: SweepConfig,
    device: torch.device,
    *,
    policy_architecture: PolicyArchitecture,
) -> StateFeatureBuilder:
    return StateFeatureBuilder(
        strike=config.strike,
        maturity=config.maturity,
        include_log_moneyness=True,
        include_time_to_maturity=(policy_architecture == "shared"),
        include_inventory=False,
        volatility_feature="none",
        bs_observables=("implied_vol",),
    ).to(device)


def _make_state_enricher(
    config: SweepConfig,
    *,
    bs_pricer: BlackScholesPricer,
    market_pricer: HestonPricer,
):
    return make_heston_market_implied_black_scholes_state_enricher(
        bs_pricer=bs_pricer,
        market_pricer=market_pricer,
        strike=config.strike,
        maturity=config.maturity,
        required_observables=("implied_vol", "delta"),
    )


def _simulate(
    config: SweepConfig,
    *,
    device: torch.device,
    control_grid: SimulationGrid,
    batch_size: int,
    seed: int,
) -> SimulationResult:
    model = _make_model(config, device)
    model.bind(control_grid)
    generator = torch.Generator(device=device.type).manual_seed(seed)
    return model.simulate(batch_size=batch_size, generator=generator)


def _state_at_time(
    *,
    simulated: SimulationResult,
    control_grid: SimulationGrid,
    time_idx: int,
) -> SimulationState:
    spot_t = simulated.spot[:, time_idx]
    previous_idx = time_idx if time_idx == 0 else time_idx - 1
    previous_spot = simulated.spot[:, previous_idx]
    log_return = torch.zeros_like(spot_t)
    if time_idx > 0:
        log_return = torch.log(spot_t / previous_spot)

    current_time = float(control_grid.time_grid[time_idx].item())
    prev_time = float(control_grid.time_grid[previous_idx].item())
    next_time = (
        float(control_grid.time_grid[time_idx + 1].item())
        if time_idx + 1 < control_grid.num_times()
        else current_time
    )
    return SimulationState(
        spot=spot_t,
        spot_previous=previous_spot,
        variance=(
            simulated.variance[:, time_idx]
            if simulated.variance is not None
            else None
        ),
        short_rate=(
            simulated.short_rate[:, time_idx]
            if simulated.short_rate is not None
            else None
        ),
        inventory=None,
        log_return=log_return,
        t_prev=prev_time,
        t=current_time,
        t_next=next_time,
    )


def _build_cached_dataset(
    *,
    config: SweepConfig,
    device: torch.device,
    control_grid: SimulationGrid,
    batch_size: int,
    seed: int,
    feature_builder: StateFeatureBuilder,
    state_enricher,
) -> CachedSupervisedDataset:
    with torch.no_grad():
        simulation = _simulate(
            config,
            device=device,
            control_grid=control_grid,
            batch_size=batch_size,
            seed=seed,
        )
        features_by_time: list[torch.Tensor] = []
        targets_by_time: list[torch.Tensor] = []
        for time_idx in range(control_grid.num_times()):
            state = _state_at_time(
                simulated=simulation,
                control_grid=control_grid,
                time_idx=time_idx,
            )
            maybe_state = state_enricher(state)
            if maybe_state is not None:
                state = maybe_state
            if state.bs_delta is None:
                raise RuntimeError("state.bs_delta must be populated for supervised targets.")
            features_by_time.append(feature_builder.build(state).detach())
            targets_by_time.append(state.bs_delta.detach())
    return CachedSupervisedDataset(
        features_by_time=tuple(features_by_time),
        targets_by_time=tuple(targets_by_time),
        decision_times=control_grid.time_grid.detach().clone(),
    )


def _architecture_label(
    hidden_sizes: tuple[int, ...],
    *,
    policy_architecture: PolicyArchitecture,
) -> str:
    return f"{policy_architecture}_{'x'.join(str(size) for size in hidden_sizes)}"


def _build_policy(
    *,
    feature_builder: StateFeatureBuilder,
    control_grid: SimulationGrid,
    hidden_sizes: tuple[int, ...],
    policy_architecture: PolicyArchitecture,
) -> DeepPolicy | TimeIndexedDeepPolicy:
    if policy_architecture == "shared":
        return DeepPolicy(
            feature_builder=feature_builder,
            hidden_sizes=hidden_sizes,
            position_limit=None,
        )
    return TimeIndexedDeepPolicy(
        feature_builder=feature_builder,
        decision_times=control_grid.time_grid,
        hidden_sizes=hidden_sizes,
        position_limit=None,
    )


def _predict_for_time(
    *,
    policy: DeepPolicy | TimeIndexedDeepPolicy,
    features: torch.Tensor,
    dataset: CachedSupervisedDataset,
    time_idx: int,
) -> torch.Tensor:
    if isinstance(policy, TimeIndexedDeepPolicy):
        return policy.networks[time_idx](features).squeeze(-1)
    del dataset, time_idx
    return policy.network(features).squeeze(-1)


def _compute_dataset_loss(
    *,
    policy: DeepPolicy | TimeIndexedDeepPolicy,
    dataset: CachedSupervisedDataset,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for time_idx, features in enumerate(dataset.features_by_time):
        predictions = _predict_for_time(
            policy=policy,
            features=features,
            dataset=dataset,
            time_idx=time_idx,
        )
        targets = dataset.targets_by_time[time_idx]
        losses.append(torch.nn.functional.mse_loss(predictions, targets))
    return torch.stack(losses).mean()


def _train_architecture(
    *,
    policy: DeepPolicy | TimeIndexedDeepPolicy,
    train_dataset: CachedSupervisedDataset,
    val_dataset: CachedSupervisedDataset,
    config: SweepConfig,
) -> PretrainingSummary:
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_decay_factor,
        patience=config.lr_patience,
        threshold=config.early_stopping_min_delta,
        threshold_mode="abs",
        min_lr=config.min_learning_rate,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    learning_rates: list[float] = []
    best_val_loss = float("inf")
    best_iteration = -1
    best_policy_state: dict[str, torch.Tensor] | None = None
    no_improvement_count = 0
    stopped_early = False
    stop_reason = "reached_max_iterations"
    start_time = time.perf_counter()

    for iteration in range(config.train_iterations):
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        loss = _compute_dataset_loss(policy=policy, dataset=train_dataset)
        loss.backward()
        if config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
        optimizer.step()

        train_loss_value = float(loss.item())
        train_losses.append(train_loss_value)
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        message = (
            f"iter={iteration}, train_loss={train_loss_value:.8f}, "
            f"lr={learning_rates[-1]:.6g}"
        )

        if iteration % config.validate_every == 0:
            policy.eval()
            with torch.no_grad():
                val_loss_value = float(
                    _compute_dataset_loss(policy=policy, dataset=val_dataset).item()
                )
            val_losses.append(val_loss_value)

            lr_before = float(optimizer.param_groups[0]["lr"])
            scheduler.step(val_loss_value)
            lr_after = float(optimizer.param_groups[0]["lr"])

            improved = val_loss_value < best_val_loss - config.early_stopping_min_delta
            if improved:
                best_val_loss = val_loss_value
                best_iteration = iteration
                no_improvement_count = 0
                best_policy_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in policy.state_dict().items()
                }
            elif iteration >= config.early_stopping_warmup:
                no_improvement_count += 1

            if lr_after < lr_before - 1e-15 and best_policy_state is not None:
                policy.load_state_dict(best_policy_state)
                message += ", reloaded_best_checkpoint=True"

            message += f", val_loss={val_loss_value:.8f}, best_val={best_val_loss:.8f}"

            if (
                iteration >= config.early_stopping_warmup
                and no_improvement_count >= config.early_stopping_patience
            ):
                stopped_early = True
                stop_reason = "validation_plateau"
                if config.verbose:
                    print(message)
                break

            if (
                iteration >= config.early_stopping_warmup
                and float(optimizer.param_groups[0]["lr"])
                <= config.min_learning_rate + 1e-12
                and no_improvement_count > 0
            ):
                stopped_early = True
                stop_reason = "min_learning_rate_reached"
                if config.verbose:
                    print(message)
                break

        if config.verbose:
            print(message)

    if best_policy_state is not None:
        policy.load_state_dict(best_policy_state)

    elapsed_seconds = time.perf_counter() - start_time
    return PretrainingSummary(
        train_losses=train_losses,
        val_losses=val_losses,
        learning_rates=learning_rates,
        best_val_loss=best_val_loss,
        best_iteration=best_iteration,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        elapsed_seconds=elapsed_seconds,
    )


def _evaluate_architecture(
    *,
    policy: DeepPolicy | TimeIndexedDeepPolicy,
    dataset: CachedSupervisedDataset,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    absolute_errors: list[torch.Tensor] = []
    squared_errors: list[torch.Tensor] = []
    per_timestep_rows: list[dict[str, float]] = []
    with torch.no_grad():
        for time_idx, features in enumerate(dataset.features_by_time):
            predictions = _predict_for_time(
                policy=policy,
                features=features,
                dataset=dataset,
                time_idx=time_idx,
            )
            targets = dataset.targets_by_time[time_idx]
            abs_error = (predictions - targets).abs()
            sq_error = (predictions - targets).square()
            absolute_errors.append(abs_error)
            squared_errors.append(sq_error)
            per_timestep_rows.append(
                {
                    "time_index": float(time_idx),
                    "time": float(dataset.decision_times[time_idx].item()),
                    "rmse": float(sq_error.mean().sqrt().item()),
                    "mae": float(abs_error.mean().item()),
                    "max_abs_error": float(abs_error.max().item()),
                }
            )

        all_abs_error = torch.cat(absolute_errors, dim=0)
        all_sq_error = torch.cat(squared_errors, dim=0)

    overall = {
        "holdout_mse": float(all_sq_error.mean().item()),
        "holdout_rmse": float(all_sq_error.mean().sqrt().item()),
        "holdout_mae": float(all_abs_error.mean().item()),
        "holdout_abs_error_q95": float(torch.quantile(all_abs_error, 0.95).item()),
        "holdout_abs_error_q99": float(torch.quantile(all_abs_error, 0.99).item()),
        "holdout_max_abs_error": float(all_abs_error.max().item()),
        "mean_per_timestep_rmse": float(
            torch.tensor([row["rmse"] for row in per_timestep_rows]).mean().item()
        ),
        "worst_per_timestep_rmse": float(
            torch.tensor([row["rmse"] for row in per_timestep_rows]).max().item()
        ),
        "worst_timestep_index": int(
            torch.tensor([row["rmse"] for row in per_timestep_rows]).argmax().item()
        ),
    }
    return overall, per_timestep_rows


def _save_resolved_config(path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("rows must contain at least one row.")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _resolve_tracking_uri(config: SweepConfig) -> str:
    if config.mlflow_tracking_uri is not None:
        return config.mlflow_tracking_uri
    return (Path(get_original_cwd()) / "mlruns").resolve().as_uri()


def _format_param_value(value: Any) -> str | float | int:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, tuple):
        return json.dumps(value)
    return json.dumps(value)


def _log_config_to_mlflow(config: SweepConfig) -> None:
    mlflow.log_params(
        {
            key: _format_param_value(value)
            for key, value in asdict(config).items()
            if value is not None
        }
    )


@hydra.main(
    version_base="1.3",
    config_path="../conf",
    config_name="time_indexed_bs_supervised_sweep",
)
def main(cfg: DictConfig) -> None:
    config = _config_from_hydra(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(output_dir / "resolved_config.yaml", cfg)

    tracking_uri = _resolve_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    run_name = config.mlflow_run_name or f"seed_{config.seed}"

    device = _resolve_device(config.device)
    _set_seed(config.seed)

    control_grid = _make_control_grid(config, device)
    market_pricer = _make_market_pricer(config, device)
    black_scholes_pricer = _make_black_scholes_pricer(config, device)
    state_enricher = _make_state_enricher(
        config,
        bs_pricer=black_scholes_pricer,
        market_pricer=market_pricer,
    )
    policy_architectures: tuple[PolicyArchitecture, ...] = ("shared", "time_indexed")
    feature_builders: dict[PolicyArchitecture, StateFeatureBuilder] = {}
    datasets_by_policy_architecture: dict[
        PolicyArchitecture,
        tuple[CachedSupervisedDataset, CachedSupervisedDataset, CachedSupervisedDataset],
    ] = {}
    for policy_architecture in policy_architectures:
        feature_builder = _make_feature_builder(
            config,
            device,
            policy_architecture=policy_architecture,
        )
        feature_builders[policy_architecture] = feature_builder
        datasets_by_policy_architecture[policy_architecture] = (
            _build_cached_dataset(
                config=config,
                device=device,
                control_grid=control_grid,
                batch_size=config.train_paths,
                seed=config.seed + config.train_seed_offset,
                feature_builder=feature_builder,
                state_enricher=state_enricher,
            ),
            _build_cached_dataset(
                config=config,
                device=device,
                control_grid=control_grid,
                batch_size=config.val_paths,
                seed=config.seed + config.val_seed_offset,
                feature_builder=feature_builder,
                state_enricher=state_enricher,
            ),
            _build_cached_dataset(
                config=config,
                device=device,
                control_grid=control_grid,
                batch_size=config.holdout_paths,
                seed=config.seed + config.holdout_seed_offset,
                feature_builder=feature_builder,
                state_enricher=state_enricher,
            ),
        )

    architecture_results: list[ArchitectureResult] = []
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    per_timestep_dir = output_dir / "per_timestep"
    per_timestep_dir.mkdir(exist_ok=True)

    with mlflow.start_run(run_name=run_name):
        _log_config_to_mlflow(config)

        for hidden_sizes in config.architectures:
            for policy_architecture in policy_architectures:
                label = _architecture_label(
                    hidden_sizes,
                    policy_architecture=policy_architecture,
                )
                feature_builder = feature_builders[policy_architecture]
                train_dataset, val_dataset, holdout_dataset = (
                    datasets_by_policy_architecture[policy_architecture]
                )
                policy = _build_policy(
                    feature_builder=feature_builder,
                    control_grid=control_grid,
                    hidden_sizes=hidden_sizes,
                    policy_architecture=policy_architecture,
                ).to(device)
                summary = _train_architecture(
                    policy=policy,
                    train_dataset=train_dataset,
                    val_dataset=val_dataset,
                    config=config,
                )
                holdout_metrics, per_timestep_rows = _evaluate_architecture(
                    policy=policy,
                    dataset=holdout_dataset,
                )
                result = ArchitectureResult(
                    label=label,
                    policy_architecture=policy_architecture,
                    hidden_sizes=hidden_sizes,
                    pretraining_summary=summary,
                    **holdout_metrics,
                )
                architecture_results.append(result)

                torch.save(
                    {
                        "state_dict": policy.state_dict(),
                        "policy_architecture": policy_architecture,
                        "hidden_sizes": hidden_sizes,
                        "config": asdict(config),
                        "metrics": result.to_row(),
                    },
                    checkpoints_dir / f"{label}.pt",
                )
                _write_rows_csv(
                    per_timestep_dir / f"{label}_metrics.csv",
                    per_timestep_rows,
                )

                mlflow.log_metric(f"{label}.holdout_mse", result.holdout_mse)
                mlflow.log_metric(f"{label}.holdout_mae", result.holdout_mae)
                mlflow.log_metric(
                    f"{label}.holdout_max_abs_error",
                    result.holdout_max_abs_error,
                )
                mlflow.log_metric(f"{label}.best_val_loss", summary.best_val_loss)

                del policy
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        sorted_results = sorted(
            architecture_results,
            key=lambda result: result.holdout_mse,
        )
        summary_rows = [result.to_row() for result in sorted_results]
        _write_rows_csv(output_dir / "sweep_summary.csv", summary_rows)

        summary_payload = {
            "config": asdict(config),
            "results": summary_rows,
            "best_architecture": summary_rows[0],
        }
        (output_dir / "sweep_summary.json").write_text(
            json.dumps(summary_payload, indent=2),
            encoding="utf-8",
        )

        mlflow.log_artifact(str(output_dir / "resolved_config.yaml"))
        mlflow.log_artifact(str(output_dir / "sweep_summary.csv"))
        mlflow.log_artifact(str(output_dir / "sweep_summary.json"))
        mlflow.log_artifacts(str(checkpoints_dir), artifact_path="checkpoints")
        mlflow.log_artifacts(str(per_timestep_dir), artifact_path="per_timestep")
        best = sorted_results[0]
        mlflow.log_metric("best.holdout_mse", best.holdout_mse)
        mlflow.log_metric("best.holdout_mae", best.holdout_mae)
        mlflow.log_metric("best.holdout_max_abs_error", best.holdout_max_abs_error)

    print(f"Hydra output dir: {output_dir.resolve()}")
    print(f"MLflow tracking uri: {tracking_uri}")
    print(tabulate(summary_rows, headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
