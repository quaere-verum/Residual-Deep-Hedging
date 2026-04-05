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

from european_put_mvp import _concat_hedge_results, _make_model
import paper_suite_common as common


@dataclass(frozen=True, slots=True)
class PnLDecompositionConfig:
    weekly_suite_dir: str
    device: str
    policies: tuple[str, ...]


def _config_from_hydra(cfg: DictConfig) -> PnLDecompositionConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    raw_policies = resolved.get("policies", ["bs_delta", "deep", "residual"])
    if not isinstance(raw_policies, list) or not raw_policies:
        raise ValueError("policies must be a non-empty list.")
    return PnLDecompositionConfig(
        weekly_suite_dir=str(resolved.get("weekly_suite_dir", "")),
        device=str(resolved.get("device", "source")),
        policies=tuple(str(value) for value in raw_policies),
    )


def _save_resolved_config(*, path: Path, cfg: DictConfig) -> None:
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _tail_mean(values: torch.Tensor, quantile: float) -> float:
    cutoff = torch.quantile(values, quantile)
    tail = values[values <= cutoff]
    return float(tail.mean().item())


def _iterate_batches(bundle: common.LoadedRunBundle):
    master_grid = bundle.control_grid.merge(bundle.engines["bs_delta"].product.get_timegrid())
    decision_indices = master_grid.find_times_in_grid(bundle.control_grid.time_grid)
    maturity_index = int(
        master_grid.find_times_in_grid(
            torch.tensor(
                [bundle.run_config.maturity],
                device=bundle.device,
                dtype=master_grid.time_grid.dtype,
            )
        ).item()
    )
    num_batches, batch_size, seed_offset = common.reevaluation_settings(bundle.run_config)

    for engine in bundle.engines.values():
        engine.bind(bundle.control_grid)
        engine.policy.eval()

    for batch_idx in range(num_batches):
        seed = bundle.run_config.seed + seed_offset + batch_idx
        model = _make_model(bundle.run_config, bundle.device)
        model.bind(master_grid)
        generator = torch.Generator(device=bundle.device.type).manual_seed(seed)
        simulation = model.simulate(batch_size=batch_size, generator=generator)
        hedge_results = {}
        with torch.no_grad():
            for policy_name, engine in bundle.engines.items():
                hedge_results[policy_name] = engine.run(simulation)
        yield simulation, hedge_results, decision_indices, maturity_index


def _component_frame(
    *,
    bundle: common.LoadedRunBundle,
    policy_name: str,
    simulation,
    hedge_result,
    decision_indices: torch.Tensor,
    maturity_index: int,
) -> pd.DataFrame:
    decision_spots = simulation.spot[:, decision_indices]
    final_spot = simulation.spot[:, maturity_index]

    trading_cashflow_path = -(hedge_result.trade_path[:, :-1] * decision_spots)
    liquidation_cashflow = -(hedge_result.trade_path[:, -1] * final_spot)
    trading_cashflow = trading_cashflow_path.sum(dim=1)
    trading_cost = hedge_result.transaction_cost_path[:, :-1].sum(dim=1)
    liquidation_cost = hedge_result.transaction_cost_path[:, -1]
    total_cost = hedge_result.transaction_cost_path.sum(dim=1)
    pre_liquidation_inventory = hedge_result.inventory_path[:, -2]
    gross_hedging_pnl = (
        bundle.initial_cash
        + trading_cashflow
        + liquidation_cashflow
        - hedge_result.payoff
    )
    reconstruction_gap = (
        bundle.initial_cash
        + trading_cashflow
        + liquidation_cashflow
        - total_cost
        - hedge_result.payoff
        - hedge_result.pnl
    )

    return pd.DataFrame(
        {
            "policy_name": policy_name,
            "initial_cash": np.full(hedge_result.pnl.shape[0], bundle.initial_cash, dtype=float),
            "payoff": hedge_result.payoff.detach().cpu().numpy(),
            "trading_cashflow": trading_cashflow.detach().cpu().numpy(),
            "liquidation_cashflow": liquidation_cashflow.detach().cpu().numpy(),
            "trading_cost": trading_cost.detach().cpu().numpy(),
            "liquidation_cost": liquidation_cost.detach().cpu().numpy(),
            "total_cost": total_cost.detach().cpu().numpy(),
            "gross_hedging_pnl": gross_hedging_pnl.detach().cpu().numpy(),
            "net_pnl": hedge_result.pnl.detach().cpu().numpy(),
            "terminal_wealth": hedge_result.terminal_wealth.detach().cpu().numpy(),
            "pre_liquidation_inventory": pre_liquidation_inventory.detach().cpu().numpy(),
            "abs_pre_liquidation_inventory": pre_liquidation_inventory.abs().detach().cpu().numpy(),
            "reconstruction_gap": reconstruction_gap.detach().cpu().numpy(),
        }
    )


def _summary_row(
    *,
    bundle: common.LoadedRunBundle,
    policy_name: str,
    pooled_result,
    component_frame: pd.DataFrame,
) -> dict[str, Any]:
    net_pnl = pooled_result.pnl.detach().cpu()
    gross_pnl = torch.tensor(
        component_frame["gross_hedging_pnl"].to_numpy(dtype=np.float32)
    )
    return {
        "policy_name": policy_name,
        "risk": float(bundle.risk_measure.evaluate(pooled_result).item()),
        "mean_payoff": float(component_frame["payoff"].mean()),
        "mean_trading_cashflow": float(component_frame["trading_cashflow"].mean()),
        "mean_liquidation_cashflow": float(component_frame["liquidation_cashflow"].mean()),
        "mean_trading_cost": float(component_frame["trading_cost"].mean()),
        "mean_liquidation_cost": float(component_frame["liquidation_cost"].mean()),
        "mean_total_cost": float(component_frame["total_cost"].mean()),
        "mean_abs_pre_liquidation_inventory": float(
            component_frame["abs_pre_liquidation_inventory"].mean()
        ),
        "gross_mean_pnl": float(component_frame["gross_hedging_pnl"].mean()),
        "gross_pnl_std": float(component_frame["gross_hedging_pnl"].std(ddof=0)),
        "net_mean_pnl": float(component_frame["net_pnl"].mean()),
        "net_pnl_std": float(component_frame["net_pnl"].std(ddof=0)),
        "net_pnl_q01": float(torch.quantile(net_pnl, 0.01).item()),
        "net_pnl_q05": float(torch.quantile(net_pnl, 0.05).item()),
        "net_pnl_es01": _tail_mean(net_pnl, 0.01),
        "net_pnl_es05": _tail_mean(net_pnl, 0.05),
        "gross_pnl_q01": float(torch.quantile(gross_pnl, 0.01).item()),
        "gross_pnl_q05": float(torch.quantile(gross_pnl, 0.05).item()),
        "gross_pnl_es01": _tail_mean(gross_pnl, 0.01),
        "gross_pnl_es05": _tail_mean(gross_pnl, 0.05),
        "max_abs_reconstruction_gap": float(
            component_frame["reconstruction_gap"].abs().max()
        ),
    }


def _plot_mean_components(
    *,
    frame: pd.DataFrame,
    objective_label: str,
    output_path: Path,
) -> None:
    policies = list(frame["policy_name"])
    components = [
        ("gross_mean_pnl", "Gross hedging PnL"),
        ("mean_total_cost", "-Transaction cost"),
        ("net_mean_pnl", "Net PnL"),
    ]
    x = np.arange(len(policies), dtype=float)
    width = 0.24

    fig, axis = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    for idx, (column, label) in enumerate(components):
        values = frame[column].to_numpy(dtype=float)
        if column == "mean_total_cost":
            values = -values
        offset = (idx - (len(components) - 1) / 2.0) * width
        axis.bar(x + offset, values, width=width, label=label)
    axis.set_xticks(x)
    axis.set_xticklabels(policies)
    axis.set_ylabel("Mean contribution")
    axis.set_title(f"{objective_label}: condensed terminal PnL decomposition")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=3)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_gross_vs_net_dispersion(
    *,
    frame: pd.DataFrame,
    objective_label: str,
    output_path: Path,
) -> None:
    policies = list(frame["policy_name"])
    x = np.arange(len(policies), dtype=float)
    width = 0.32

    fig, axis = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    axis.bar(
        x - width / 2.0,
        frame["gross_pnl_std"].to_numpy(dtype=float),
        width=width,
        label="Gross hedging PnL std",
    )
    axis.bar(
        x + width / 2.0,
        frame["net_pnl_std"].to_numpy(dtype=float),
        width=width,
        label="Net PnL std",
    )
    axis.set_xticks(x)
    axis.set_xticklabels(policies)
    axis.set_ylabel("Standard deviation")
    axis.set_title(f"{objective_label}: gross vs net PnL dispersion")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../conf", config_name="pnl_decomposition_analysis")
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

    combined_summaries: list[pd.DataFrame] = []
    for objective in ("mse", "entropic"):
        bundle = common.load_run_bundle(
            source_run_dir=main_paths.run_dirs[objective],
            device_name=config.device,
        )
        result_batches = {policy_name: [] for policy_name in config.policies}
        component_frames = {policy_name: [] for policy_name in config.policies}

        for simulation, hedge_results, decision_indices, maturity_index in _iterate_batches(bundle):
            for policy_name in config.policies:
                result_batches[policy_name].append(hedge_results[policy_name])
                component_frames[policy_name].append(
                    _component_frame(
                        bundle=bundle,
                        policy_name=policy_name,
                        simulation=simulation,
                        hedge_result=hedge_results[policy_name],
                        decision_indices=decision_indices,
                        maturity_index=maturity_index,
                    )
                )

        objective_dir = output_root / objective
        objective_dir.mkdir(parents=True, exist_ok=True)
        summary_rows: list[dict[str, Any]] = []
        for policy_name in config.policies:
            pooled_result = _concat_hedge_results(result_batches[policy_name])
            component_frame = pd.concat(component_frames[policy_name], ignore_index=True)
            component_frame.to_csv(
                objective_dir / f"{policy_name}_pathwise_components.csv",
                index=False,
            )
            summary_rows.append(
                _summary_row(
                    bundle=bundle,
                    policy_name=policy_name,
                    pooled_result=pooled_result,
                    component_frame=component_frame,
                )
            )

        summary_frame = pd.DataFrame(summary_rows)
        summary_frame["objective"] = common.objective_display_name(objective)
        summary_frame.to_csv(objective_dir / "component_summary.csv", index=False)
        combined_summaries.append(summary_frame)

        _plot_mean_components(
            frame=summary_frame,
            objective_label=common.objective_display_name(objective),
            output_path=objective_dir / "mean_component_decomposition.png",
        )
        _plot_gross_vs_net_dispersion(
            frame=summary_frame,
            objective_label=common.objective_display_name(objective),
            output_path=objective_dir / "gross_vs_net_dispersion.png",
        )

    combined_summary = pd.concat(combined_summaries, ignore_index=True)
    combined_summary.to_csv(output_root / "combined_component_summary.csv", index=False)
    print(f"PnL decomposition output dir: {output_root}")
    print()
    print(
        tabulate(
            combined_summary[
                [
                    "objective",
                    "policy_name",
                    "mean_trading_cashflow",
                    "mean_total_cost",
                    "gross_pnl_std",
                    "net_pnl_std",
                    "mean_abs_pre_liquidation_inventory",
                    "max_abs_reconstruction_gap",
                ]
            ].to_dict(orient="records"),
            headers="keys",
            floatfmt=".6f",
        )
    )


if __name__ == "__main__":
    main()
