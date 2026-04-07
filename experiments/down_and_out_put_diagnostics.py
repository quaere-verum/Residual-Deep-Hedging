from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

try:
    from down_and_out_put_architecture_robustness import (
        _make_feature_builder,
        _make_product,
        _make_state_enricher,
    )
    from european_put_mvp import (
        ExperimentConfig,
        _make_control_grid,
        _make_deep_policy,
        _make_market_pricer,
    )
except ModuleNotFoundError:
    from experiments.down_and_out_put_architecture_robustness import (
        _make_feature_builder,
        _make_product,
        _make_state_enricher,
    )
    from experiments.european_put_mvp import (
        ExperimentConfig,
        _make_control_grid,
        _make_deep_policy,
        _make_market_pricer,
    )
from reshedge import (
    BSDeltaPolicy,
    ConstantHedgePolicy,
    HedgingEngine,
    ResidualPolicy,
)
from reshedge.pricing.black_scholes import BlackScholesPricer


@dataclass(frozen=True, slots=True)
class BarrierBenchmarkInfo:
    strike: float
    barrier: float
    benchmark_vol_mode: str


def _resolve_source_run_dir(raw: str) -> Path:
    if raw:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"source_run_dir does not exist: {path}")
        return path

    candidates = sorted(
        Path("outputs").glob(
            "down_and_out_put_architecture_robustness*/*/*/runs/*/architecture/*/summary.json"
        ),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            "source_run_dir was not provided and no barrier architecture summaries were found "
            "under outputs/down_and_out_put_architecture_robustness*."
        )
    return candidates[-1].parent.resolve()


def _load_source_summary(
    source_run_dir: Path,
) -> tuple[ExperimentConfig, float, BarrierBenchmarkInfo, dict[str, Any]]:
    summary_path = source_run_dir / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    config_payload = dict(payload["config"])
    config_payload.setdefault("post_pretraining_scheduler_warmup_iterations", 0)
    config_payload.setdefault("post_pretraining_checkpoint_warmup_iterations", 0)
    config_payload.setdefault("post_pretraining_reload_best_checkpoint_on_lr_drop", True)
    run_config = ExperimentConfig(**config_payload)

    product_payload = payload.get("product", {})
    benchmark_info = BarrierBenchmarkInfo(
        strike=float(product_payload["strike"]),
        barrier=float(product_payload["barrier"]),
        benchmark_vol_mode=str(product_payload["benchmark_vol_mode"]),
    )
    initial_cash_info = payload.get("initial_cash_info", {})
    initial_cash = float(initial_cash_info["initial_cash"])
    return run_config, initial_cash, benchmark_info, payload


def _save_resolved_config(*, path: Path, cfg) -> None:
    from omegaconf import OmegaConf

    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def _load_checkpoint(path: Path, *, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def _load_policy_suite(
    *,
    source_run_dir: Path,
    run_config: ExperimentConfig,
    benchmark_info: BarrierBenchmarkInfo,
    initial_cash: float,
    device: torch.device,
) -> tuple[dict[str, HedgingEngine], Any, Any, ResidualPolicy]:
    black_scholes_pricer = BlackScholesPricer(
        volatility=run_config.bs_reference_vol,
        risk_free_rate=run_config.risk_free_rate,
    ).to(device)
    market_pricer = _make_market_pricer(run_config, device)
    state_enricher = _make_state_enricher(
        config=run_config,
        benchmark_config=benchmark_info,
        pricer=black_scholes_pricer,
        market_pricer=market_pricer,
        barrier=benchmark_info.barrier,
        strike=benchmark_info.strike,
    )

    control_grid = _make_control_grid(run_config, device)
    deep_feature_builder = _make_feature_builder(
        config=run_config,
        strike=benchmark_info.strike,
        device=device,
    )
    deep_policy = _make_deep_policy(
        run_config,
        feature_builder=deep_feature_builder,
        control_grid=control_grid,
        device=device,
    )
    deep_checkpoint = _load_checkpoint(
        source_run_dir / "checkpoints" / "deep.pt",
        device=device,
    )
    deep_policy.load_state_dict(deep_checkpoint["state_dict"])
    deep_policy.eval()

    residual_feature_builder = _make_feature_builder(
        config=run_config,
        strike=benchmark_info.strike,
        device=device,
    )
    residual_policy = ResidualPolicy(
        benchmark_policy=BSDeltaPolicy().to(device),
        feature_builder=residual_feature_builder,
        hidden_sizes=run_config.hidden_sizes,
        zero_init_output=True,
    ).to(device)
    residual_checkpoint = _load_checkpoint(
        source_run_dir / "checkpoints" / "residual.pt",
        device=device,
    )
    residual_policy.load_state_dict(residual_checkpoint["state_dict"])
    residual_policy.eval()

    def _make_engine(policy: torch.nn.Module, *, enrich: bool) -> HedgingEngine:
        return HedgingEngine(
            product=_make_product(
                config=run_config,
                strike=benchmark_info.strike,
                barrier=benchmark_info.barrier,
                device=device,
            ),
            policy=policy,
            initial_cash=initial_cash,
            transaction_cost_rate=run_config.transaction_cost_rate,
            max_abs_position=run_config.max_abs_position,
            state_enricher=state_enricher if enrich else None,
        )

    engines = {
        "no_hedge": _make_engine(ConstantHedgePolicy(0.0).to(device), enrich=False),
        "bs_delta": _make_engine(BSDeltaPolicy().to(device), enrich=True),
        "deep": _make_engine(deep_policy, enrich=True),
        "residual": _make_engine(residual_policy, enrich=True),
    }
    return engines, state_enricher, deep_policy, residual_policy
