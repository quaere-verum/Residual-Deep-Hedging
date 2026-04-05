from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from reshedge.execution.hedge_result import HedgeResult
from reshedge.risk.base import RiskMeasure


@dataclass(frozen=True, slots=True)
class HedgeMetrics:
    policy_name: str
    risk: float
    mean_pnl: float
    pnl_std: float
    mean_terminal_wealth: float
    mean_payoff: float
    mean_transaction_cost: float
    turnover: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def summarize_hedge_result(
    *,
    policy_name: str,
    hedge_result: HedgeResult,
    risk_measure: RiskMeasure,
) -> HedgeMetrics:
    with torch.no_grad():
        risk = float(risk_measure.evaluate(hedge_result).item())
        mean_pnl = float(hedge_result.pnl.mean().item())
        pnl_std = float(hedge_result.pnl.std(unbiased=False).item())
        mean_terminal_wealth = float(hedge_result.terminal_wealth.mean().item())
        mean_payoff = float(hedge_result.payoff.mean().item())
        mean_transaction_cost = float(
            hedge_result.transaction_cost_path.sum(dim=1).mean().item()
        )
        turnover = float(hedge_result.trade_path.abs().sum(dim=1).mean().item())

    return HedgeMetrics(
        policy_name=policy_name,
        risk=risk,
        mean_pnl=mean_pnl,
        pnl_std=pnl_std,
        mean_terminal_wealth=mean_terminal_wealth,
        mean_payoff=mean_payoff,
        mean_transaction_cost=mean_transaction_cost,
        turnover=turnover,
    )
