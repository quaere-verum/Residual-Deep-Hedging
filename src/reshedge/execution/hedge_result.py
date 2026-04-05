from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class HedgeResult:
    """Outputs and diagnostics from a single hedging rollout."""

    pnl: Tensor
    terminal_wealth: Tensor
    payoff: Tensor
    inventory_path: Tensor
    trade_path: Tensor
    transaction_cost_path: Tensor
    wealth_path: Tensor
    benchmark_delta_path: Tensor | None = None
