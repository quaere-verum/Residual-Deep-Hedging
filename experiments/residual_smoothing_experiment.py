from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from tabulate import tabulate
import torch
from torch import nn

from european_put_mvp import _concat_hedge_results, _make_model
import paper_suite_common as common
from reshedge.execution.hedge_result import HedgeResult
from reshedge.execution.hedging_engine import HedgingEngine
from reshedge.policies.base import HedgePolicy
from reshedge.products.european_put import EuropeanPut


@dataclass(frozen=True, slots=True)
class ResidualSmoothingConfig:
    weekly_suite_dir: str
    device: str
    hidden_sizes: tuple[int, ...]
    max_epochs: int
    learning_rate: float
    weight_decay: float
    validation_fraction: float
    patience: int
    late_time_quantile: float
    surface_num_late_slices: int


class _SmoothResidualNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(last_dim, hidden_size))
            layers.append(nn.Tanh())
            last_dim = hidden_size
        layers.append(nn.Linear(last_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class SmoothedResidualPolicy(HedgePolicy):
    def __init__(
        self,
        *,
        benchmark_policy: torch.nn.Module,
        feature_builder: torch.nn.Module,
        residual_network: nn.Module,
        feature_mean: torch.Tensor,
        feature_std: torch.Tensor,
    ) -> None:
        super().__init__()
        self.benchmark_policy = benchmark_policy
        self.feature_builder = feature_builder
        self.residual_network = residual_network
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_std", feature_std)

    def residual_response(self, state) -> torch.Tensor:
        features = self.feature_builder.build(state)
        standardized = (features - self.feature_mean) / self.feature_std
        return self.residual_network(standardized)

    def forward(self, state) -> torch.Tensor:
        return self.benchmark_policy(state) + self.residual_response(state)


def _config_from_hydra(cfg: DictConfig) -> ResidualSmoothingConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_hidden_sizes = resolved.get("hidden_sizes", [16, 16])
    if not isinstance(raw_hidden_sizes, list) or not raw_hidden_sizes:
        raise ValueError("hidden_sizes must be a non-empty list.")
    return ResidualSmoothingConfig(
        weekly_suite_dir=str(resolved.get("weekly_suite_dir", "")),
        device=str(resolved.get("device", "source")),
        hidden_sizes=tuple(int(value) for value in raw_hidden_sizes),
        max_epochs=int(resolved["max_epochs"]),
        learning_rate=float(resolved["learning_rate"]),
        weight_decay=float(resolved["weight_decay"]),
        validation_fraction=float(resolved["validation_fraction"]),
        patience=int(resolved["patience"]),
        late_time_quantile=float(resolved["late_time_quantile"]),
        surface_num_late_slices=int(resolved["surface_num_late_slices"]),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _fit_smoother(
    *,
    feature_matrix: np.ndarray,
    targets: np.ndarray,
    hidden_sizes: tuple[int, ...],
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    validation_fraction: float,
    patience: int,
    device: torch.device,
) -> tuple[nn.Module, torch.Tensor, torch.Tensor, dict[str, float]]:
    num_obs = feature_matrix.shape[0]
    split_index = int((1.0 - validation_fraction) * num_obs)
    permutation = np.random.default_rng(7).permutation(num_obs)
    train_idx = permutation[:split_index]
    val_idx = permutation[split_index:]

    feature_mean = torch.tensor(
        feature_matrix[train_idx].mean(axis=0),
        device=device,
        dtype=torch.float32,
    )
    feature_std = torch.tensor(
        feature_matrix[train_idx].std(axis=0),
        device=device,
        dtype=torch.float32,
    )
    feature_std = torch.where(feature_std < 1e-6, torch.ones_like(feature_std), feature_std)

    features = torch.tensor(feature_matrix, device=device, dtype=torch.float32)
    standardized = (features - feature_mean) / feature_std
    target_tensor = torch.tensor(targets, device=device, dtype=torch.float32)

    model = _SmoothResidualNetwork(standardized.shape[1], hidden_sizes).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = nn.MSELoss()

    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for _ in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        train_pred = model(standardized[train_idx])
        train_loss = criterion(train_pred, target_tensor[train_idx])
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(standardized[val_idx])
            val_loss = float(criterion(val_pred, target_tensor[val_idx]).item())
        if val_loss + 1e-8 < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("Smoother training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        fitted = model(standardized).detach().cpu().numpy()
        val_fitted = model(standardized[val_idx]).detach().cpu().numpy()
    residuals = targets - fitted
    val_targets = targets[val_idx]
    ss_res = float(np.sum((val_targets - val_fitted) ** 2))
    ss_tot = float(np.sum((val_targets - val_targets.mean()) ** 2))
    fit_summary = {
        "train_size": int(train_idx.shape[0]),
        "val_size": int(val_idx.shape[0]),
        "best_val_loss": best_val_loss,
        "full_mae": float(np.mean(np.abs(residuals))),
        "full_rmse": float(np.sqrt(np.mean(residuals**2))),
        "val_r2": 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot,
    }
    return model, feature_mean.detach().cpu(), feature_std.detach().cpu(), fit_summary


def _evaluate_policies(
    *,
    bundle: common.LoadedRunBundle,
    policy_map: dict[str, HedgePolicy],
) -> dict[str, HedgeResult]:
    engines: dict[str, HedgingEngine] = {}
    for policy_name, policy in policy_map.items():
        if policy_name == "bs_delta":
            state_enricher = bundle.engines["bs_delta"].state_enricher
        else:
            state_enricher = bundle.engines["residual"].state_enricher
        engines[policy_name] = HedgingEngine(
            product=EuropeanPut(
                maturity=bundle.run_config.maturity,
                strike=bundle.run_config.strike,
            ).to(bundle.device),
            policy=policy,
            initial_cash=bundle.initial_cash,
            transaction_cost_rate=bundle.run_config.transaction_cost_rate,
            max_abs_position=bundle.run_config.max_abs_position,
            state_enricher=state_enricher,
        )

    for engine in engines.values():
        engine.bind(bundle.control_grid)
        engine.policy.eval()

    master_grid = bundle.control_grid.merge(engines["bs_delta"].product.get_timegrid())
    num_batches, batch_size, seed_offset = common.reevaluation_settings(bundle.run_config)
    result_batches = {policy_name: [] for policy_name in policy_map}
    for batch_idx in range(num_batches):
        seed = bundle.run_config.seed + seed_offset + batch_idx
        model = _make_model(bundle.run_config, bundle.device)
        model.bind(master_grid)
        generator = torch.Generator(device=bundle.device.type).manual_seed(seed)
        simulation = model.simulate(batch_size=batch_size, generator=generator)
        with torch.no_grad():
            for policy_name, engine in engines.items():
                result_batches[policy_name].append(engine.run(simulation))
    return {
        policy_name: _concat_hedge_results(results)
        for policy_name, results in result_batches.items()
    }


def _hedge_metrics(
    *,
    bundle: common.LoadedRunBundle,
    hedge_result: HedgeResult,
    policy_name: str,
) -> dict[str, Any]:
    return {
        "policy_name": policy_name,
        "risk": float(bundle.risk_measure.evaluate(hedge_result).item()),
        "mean_pnl": float(hedge_result.pnl.mean().item()),
        "pnl_std": float(hedge_result.pnl.std(unbiased=False).item()),
        "turnover": float(hedge_result.trade_path.abs().sum(dim=1).mean().item()),
        "mean_transaction_cost": float(
            hedge_result.transaction_cost_path.sum(dim=1).mean().item()
        ),
    }


def _surface_roughness(surface_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for policy_name, group in surface_frame.groupby("policy_name", sort=False):
        for time_value, time_group in group.groupby("t", sort=True):
            ordered = time_group.sort_values("spot")
            values = ordered["residual_correction"].to_numpy(dtype=float)
            if values.shape[0] < 3:
                continue
            second_diff = np.diff(values, n=2)
            rows.append(
                {
                    "policy_name": policy_name,
                    "t": float(time_value),
                    "time_to_maturity": float(ordered["time_to_maturity"].iloc[0]),
                    "mean_abs_second_difference": float(np.mean(np.abs(second_diff))),
                }
            )
    return pd.DataFrame(rows)


def _plot_late_slices(
    *,
    surface_frame: pd.DataFrame,
    output_path: Path,
    num_slices: int,
) -> None:
    unique_times = np.sort(surface_frame["t"].unique())
    slice_indices = sorted(
        set(np.linspace(0, len(unique_times) - 1, num=max(num_slices, 1), dtype=int))
    )
    slice_times = [float(unique_times[idx]) for idx in slice_indices]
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
        for policy_name, policy_group in subset.groupby("policy_name", sort=False):
            axis.plot(
                policy_group["spot"],
                policy_group["residual_correction"],
                linewidth=2.0,
                label=policy_name,
            )
        axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        tau = float(subset["time_to_maturity"].iloc[0])
        axis.set_title(f"t={time_value:.3f}, tau={tau:.3f}")
        axis.set_xlabel("Spot")
        axis.set_ylabel("Residual correction")
        axis.grid(alpha=0.25)
    for axis in axes_array[len(slice_times):]:
        axis.axis("off")
    handles, labels = axes_array[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../conf", config_name="residual_smoothing_experiment")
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

    all_metrics: list[pd.DataFrame] = []
    all_fit_summaries: list[dict[str, Any]] = []
    for objective in ("mse", "entropic"):
        bundle = common.load_run_bundle(
            source_run_dir=main_paths.run_dirs[objective],
            device_name=config.device,
        )
        analysis_dir = main_paths.analysis_dirs[objective]
        feature_frame = pd.read_csv(analysis_dir / "on_policy_feature_frame.csv")
        feature_columns = [
            column for column in feature_frame.columns if column.startswith("feature_")
        ]
        feature_matrix = feature_frame[feature_columns].to_numpy(dtype=np.float32)
        targets = feature_frame["residual_correction"].to_numpy(dtype=np.float32)

        network, feature_mean, feature_std, fit_summary = _fit_smoother(
            feature_matrix=feature_matrix,
            targets=targets,
            hidden_sizes=config.hidden_sizes,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            max_epochs=config.max_epochs,
            validation_fraction=config.validation_fraction,
            patience=config.patience,
            device=bundle.device,
        )
        fit_summary["objective"] = common.objective_display_name(objective)
        all_fit_summaries.append(fit_summary)

        smoothed_policy = SmoothedResidualPolicy(
            benchmark_policy=bundle.residual_policy.benchmark_policy,
            feature_builder=bundle.residual_policy.feature_builder,
            residual_network=network.to(bundle.device),
            feature_mean=feature_mean.to(bundle.device),
            feature_std=feature_std.to(bundle.device),
        ).to(bundle.device)
        smoothed_policy.eval()

        pooled_results = _evaluate_policies(
            bundle=bundle,
            policy_map={
                "bs_delta": bundle.engines["bs_delta"].policy,
                "raw_residual": bundle.residual_policy,
                "smoothed_residual": smoothed_policy,
            },
        )
        metrics_frame = pd.DataFrame(
            [
                _hedge_metrics(bundle=bundle, hedge_result=result, policy_name=policy_name)
                for policy_name, result in pooled_results.items()
            ]
        )
        metrics_frame["objective"] = common.objective_display_name(objective)
        objective_dir = output_root / objective
        objective_dir.mkdir(parents=True, exist_ok=True)
        metrics_frame.to_csv(objective_dir / "performance_comparison.csv", index=False)
        all_metrics.append(metrics_frame)

        surface_path = (
            analysis_dir / "on_policy_inventory_surface.csv"
            if (analysis_dir / "on_policy_inventory_surface.csv").exists()
            else analysis_dir / "zero_inventory_surface.csv"
        )
        surface_raw = pd.read_csv(surface_path).copy()
        surface_raw["policy_name"] = "raw_residual"

        surface_smoothed = surface_raw.copy()
        standardized = (
            torch.tensor(
                surface_smoothed[feature_columns].to_numpy(dtype=np.float32),
                device=bundle.device,
            )
            - feature_mean.to(bundle.device)
        ) / feature_std.to(bundle.device)
        with torch.no_grad():
            smoothed_response = network.to(bundle.device)(standardized).detach().cpu().numpy()
        surface_smoothed["residual_correction"] = smoothed_response
        surface_smoothed["residual_delta"] = (
            surface_smoothed["bs_delta"].to_numpy(dtype=float) + smoothed_response
        )
        surface_smoothed["policy_name"] = "smoothed_residual"

        combined_surface = pd.concat([surface_raw, surface_smoothed], ignore_index=True)
        late_cutoff = float(
            combined_surface["time_to_maturity"].quantile(config.late_time_quantile)
        )
        late_surface = combined_surface[
            combined_surface["time_to_maturity"] <= late_cutoff
        ].copy()
        late_surface.to_csv(objective_dir / "late_surface_comparison.csv", index=False)
        roughness = _surface_roughness(late_surface)
        roughness.to_csv(objective_dir / "late_surface_roughness.csv", index=False)
        _plot_late_slices(
            surface_frame=late_surface,
            output_path=objective_dir / "late_slice_comparison.png",
            num_slices=config.surface_num_late_slices,
        )

    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    combined_metrics.to_csv(output_root / "combined_performance_comparison.csv", index=False)
    fit_summary_frame = pd.DataFrame(all_fit_summaries)
    fit_summary_frame.to_csv(output_root / "surrogate_fit_summary.csv", index=False)
    print(f"Residual smoothing output dir: {output_root}")
    print()
    print(tabulate(combined_metrics.to_dict(orient="records"), headers="keys", floatfmt=".6f"))


if __name__ == "__main__":
    main()
