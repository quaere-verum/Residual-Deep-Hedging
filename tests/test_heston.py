from __future__ import annotations

import math
import unittest

import torch

from reshedge.markets.heston import HestonModel, HestonSimulationParameters
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.simulation.simulation_grid import SimulationGrid


class TestHestonPricer(unittest.TestCase):
    def test_call_put_parity_holds(self) -> None:
        pricer = HestonPricer(
            HestonPricingParameters(
                kappa=1.8,
                theta=0.04,
                vol_of_vol=0.5,
                rho=-0.7,
            ),
            integration_order=48,
            integration_upper_bound=80.0,
        )
        spot = torch.tensor([90.0, 100.0, 110.0])
        variance = torch.tensor([0.04, 0.04, 0.04])
        strike = torch.tensor([95.0, 100.0, 105.0])
        tau = torch.tensor([0.25, 0.75, 1.25])

        call = pricer.european_call_price(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=tau,
        )
        put = pricer.european_put_price(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(call - put, spot - strike, atol=3e-3, rtol=3e-3)

    def test_pricer_matches_risk_neutral_monte_carlo(self) -> None:
        pricing_parameters = HestonPricingParameters(
            kappa=1.7,
            theta=0.04,
            vol_of_vol=0.6,
            rho=-0.7,
        )
        heston = HestonPricer(
            pricing_parameters,
            integration_order=64,
            integration_upper_bound=100.0,
        )
        spot = torch.tensor([100.0])
        variance = torch.tensor([0.04])
        strike = 100.0
        tau = torch.tensor([1.0])

        analytic_call = heston.european_call_price(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=tau,
        )

        model = HestonModel(
            HestonSimulationParameters(
                s0=100.0,
                v0=0.04,
                mu=0.0,
                kappa=pricing_parameters.kappa,
                theta=pricing_parameters.theta,
                vol_of_vol=pricing_parameters.vol_of_vol,
                rho=pricing_parameters.rho,
            )
        )
        grid = SimulationGrid(time_grid=torch.linspace(0.0, 1.0, 253))
        model.bind(grid)
        result = model.simulate(
            batch_size=20_000,
            generator=torch.Generator().manual_seed(123),
        )
        payoff = torch.relu(result.spot[:, -1] - strike)
        mc_call = payoff.mean()
        mc_std_error = payoff.std(unbiased=True) / math.sqrt(payoff.numel())

        z_score = abs(mc_call - analytic_call) / mc_std_error
        self.assertLess(z_score, 3.0)

    def test_deterministic_variance_fallback_matches_black_scholes(self) -> None:
        heston = HestonPricer(
            HestonPricingParameters(
                kappa=5.0,
                theta=0.04,
                vol_of_vol=1e-4,
                rho=-0.5,
            ),
            integration_order=48,
            integration_upper_bound=80.0,
        )
        bs = BlackScholesPricer(volatility=0.2)
        spot = torch.tensor([100.0])
        variance = torch.tensor([0.04])
        strike = 100.0
        tau = torch.tensor([1.0])

        heston_call = heston.european_call_price(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=tau,
        )
        bs_call = bs.european_call_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=0.2,
        )

        torch.testing.assert_close(heston_call, bs_call, atol=5e-2, rtol=5e-3)


class TestHestonModel(unittest.TestCase):
    def test_simulation_shapes_and_nonnegative_variance(self) -> None:
        model = HestonModel(
            HestonSimulationParameters(
                s0=100.0,
                v0=0.04,
                mu=0.01,
                kappa=1.5,
                theta=0.04,
                vol_of_vol=0.5,
                rho=-0.7,
            )
        )
        grid = SimulationGrid(time_grid=torch.linspace(0.0, 1.0, 13))
        model.bind(grid)

        result = model.simulate(
            batch_size=64,
            generator=torch.Generator().manual_seed(123),
        )

        self.assertEqual(result.spot.shape, (64, grid.num_times()))
        self.assertEqual(result.log_spot.shape, (64, grid.num_times()))
        self.assertEqual(result.log_returns.shape, (64, grid.num_times() - 1))
        self.assertEqual(result.variance.shape, (64, grid.num_times()))
        self.assertTrue(torch.all(result.variance >= 0.0))
        torch.testing.assert_close(result.spot[:, 0], torch.full((64,), 100.0))


if __name__ == "__main__":
    unittest.main()
