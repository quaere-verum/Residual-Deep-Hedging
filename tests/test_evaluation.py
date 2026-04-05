from __future__ import annotations

import unittest

import torch

from reshedge.evaluation.benchmark import (
    make_black_scholes_state_enricher,
    make_heston_market_implied_black_scholes_state_enricher,
)
from reshedge.evaluation.metrics import summarize_hedge_result
from reshedge.execution.hedge_result import HedgeResult
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.risk.mse import MSERisk
from reshedge.simulation.simulation_state import SimulationState


class TestEvaluationMetrics(unittest.TestCase):
    def test_summarize_hedge_result_matches_manual_aggregates(self) -> None:
        hedge_result = HedgeResult(
            pnl=torch.tensor([1.0, -1.0]),
            terminal_wealth=torch.tensor([3.0, 1.0]),
            payoff=torch.tensor([2.0, 2.0]),
            inventory_path=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
            trade_path=torch.tensor([[1.0, -1.0], [0.5, -0.5]]),
            transaction_cost_path=torch.tensor([[0.1, 0.2], [0.05, 0.1]]),
            wealth_path=torch.tensor([[3.0, 3.0], [1.0, 1.0]]),
        )

        metrics = summarize_hedge_result(
            policy_name="demo",
            hedge_result=hedge_result,
            risk_measure=MSERisk(),
        )

        self.assertEqual(metrics.policy_name, "demo")
        self.assertAlmostEqual(metrics.risk, 1.0)
        self.assertAlmostEqual(metrics.mean_pnl, 0.0)
        self.assertAlmostEqual(metrics.pnl_std, 1.0)
        self.assertAlmostEqual(metrics.mean_terminal_wealth, 2.0)
        self.assertAlmostEqual(metrics.mean_payoff, 2.0)
        self.assertAlmostEqual(metrics.mean_transaction_cost, 0.225)
        self.assertAlmostEqual(metrics.turnover, 1.5)


class TestBlackScholesStateEnricher(unittest.TestCase):
    def test_enricher_populates_state_with_bs_observables(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2)
        state = SimulationState(
            spot=torch.tensor([100.0, 105.0]),
            t=0.25,
        )
        enricher = make_black_scholes_state_enricher(
            pricer=pricer,
            strike=100.0,
            maturity=1.0,
        )

        enriched = enricher(state)

        self.assertIs(enriched, state)
        self.assertIsNotNone(state.bs_implied_vol)
        self.assertIsNotNone(state.bs_price)
        self.assertIsNotNone(state.bs_delta)
        self.assertIsNotNone(state.bs_gamma)
        self.assertIsNotNone(state.bs_vega)
        torch.testing.assert_close(state.bs_implied_vol, torch.full_like(state.spot, 0.2))

    def test_heston_market_implied_enricher_matches_explicit_inversion(self) -> None:
        market_pricer = HestonPricer(
            HestonPricingParameters(
                kappa=1.8,
                theta=0.04,
                vol_of_vol=0.5,
                rho=-0.7,
            ),
            integration_order=32,
            integration_upper_bound=60.0,
        )
        bs_pricer = BlackScholesPricer(volatility=0.2)
        state = SimulationState(
            spot=torch.tensor([95.0, 105.0]),
            variance=torch.tensor([0.03, 0.05]),
            t=0.25,
        )
        maturity = 1.0
        strike = 100.0
        enricher = make_heston_market_implied_black_scholes_state_enricher(
            bs_pricer=bs_pricer,
            market_pricer=market_pricer,
            strike=strike,
            maturity=maturity,
        )

        enriched = enricher(state)

        self.assertIs(enriched, state)
        tau = torch.full_like(state.spot, maturity - 0.25)
        market_price = market_pricer.european_put_price(
            spot=state.spot,
            variance=state.variance,
            strike=strike,
            time_to_maturity=tau,
        )
        implied_vol = bs_pricer.implied_volatility_from_price(
            option_price=market_price,
            option_type="put",
            spot=state.spot,
            strike=strike,
            time_to_maturity=tau,
        )
        assert state.bs_implied_vol is not None
        torch.testing.assert_close(state.bs_implied_vol, implied_vol, atol=1e-5, rtol=1e-5)
        self.assertIsNotNone(state.bs_delta)
        self.assertIsNotNone(state.bs_gamma)
        self.assertIsNotNone(state.bs_vega)

    def test_heston_market_implied_enricher_only_populates_requested_observables(self) -> None:
        market_pricer = HestonPricer(
            HestonPricingParameters(
                kappa=1.8,
                theta=0.04,
                vol_of_vol=0.5,
                rho=-0.7,
            ),
            integration_order=32,
            integration_upper_bound=60.0,
        )
        bs_pricer = BlackScholesPricer(volatility=0.2)
        state = SimulationState(
            spot=torch.tensor([100.0]),
            variance=torch.tensor([0.04]),
            t=0.25,
        )
        enricher = make_heston_market_implied_black_scholes_state_enricher(
            bs_pricer=bs_pricer,
            market_pricer=market_pricer,
            strike=100.0,
            maturity=1.0,
            required_observables=("delta",),
        )

        enricher(state)

        self.assertIsNone(state.bs_implied_vol)
        self.assertIsNone(state.bs_price)
        self.assertIsNotNone(state.bs_delta)
        self.assertIsNone(state.bs_gamma)
        self.assertIsNone(state.bs_vega)


if __name__ == "__main__":
    unittest.main()
