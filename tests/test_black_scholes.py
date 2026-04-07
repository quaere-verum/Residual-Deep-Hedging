from __future__ import annotations

import unittest

import torch

from reshedge.pricing.black_scholes import BlackScholesPricer


class TestBlackScholesPricer(unittest.TestCase):
    def test_put_price_and_delta_match_known_values(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2, risk_free_rate=0.05)
        spot = torch.tensor([100.0])
        strike = 100.0
        tau = torch.tensor([1.0])

        price = pricer.european_put_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        delta = pricer.european_put_delta(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(price, torch.tensor([5.5735]), atol=1e-4, rtol=0.0)
        torch.testing.assert_close(delta, torch.tensor([-0.3632]), atol=1e-4, rtol=0.0)

    def test_put_delta_matches_finite_difference(self) -> None:
        pricer = BlackScholesPricer(volatility=0.3, risk_free_rate=0.01)
        spot = torch.tensor([80.0, 100.0, 120.0])
        strike = 100.0
        tau = torch.tensor([0.25, 0.75, 1.5])
        epsilon = 1e-3

        price_up = pricer.european_put_price(
            spot=spot + epsilon,
            strike=strike,
            time_to_maturity=tau,
        )
        price_down = pricer.european_put_price(
            spot=spot - epsilon,
            strike=strike,
            time_to_maturity=tau,
        )
        fd_delta = (price_up - price_down) / (2.0 * epsilon)

        analytic_delta = pricer.european_put_delta(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(analytic_delta, fd_delta, atol=2e-3, rtol=1e-3)

    def test_put_gamma_and_vega_match_known_values(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2, risk_free_rate=0.05)
        spot = torch.tensor([100.0])
        strike = 100.0
        tau = torch.tensor([1.0])

        gamma = pricer.european_put_gamma(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        vega = pricer.european_put_vega(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(gamma, torch.tensor([0.0188]), atol=1e-4, rtol=0.0)
        torch.testing.assert_close(vega, torch.tensor([37.5240]), atol=1e-3, rtol=0.0)

    def test_put_gamma_and_vega_match_finite_differences(self) -> None:
        pricer = BlackScholesPricer(volatility=0.3, risk_free_rate=0.01)
        spot = torch.tensor([90.0, 100.0, 110.0])
        strike = 100.0
        tau = torch.tensor([0.4, 0.8, 1.2])
        spot_epsilon = 1e-2
        vol_epsilon = 1e-4

        delta_up = pricer.european_put_delta(
            spot=spot + spot_epsilon,
            strike=strike,
            time_to_maturity=tau,
        )
        delta_down = pricer.european_put_delta(
            spot=spot - spot_epsilon,
            strike=strike,
            time_to_maturity=tau,
        )
        gamma_fd = (delta_up - delta_down) / (2.0 * spot_epsilon)

        price_up = pricer.european_put_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=0.3 + vol_epsilon,
        )
        price_down = pricer.european_put_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=0.3 - vol_epsilon,
        )
        vega_fd = (price_up - price_down) / (2.0 * vol_epsilon)

        gamma = pricer.european_put_gamma(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        vega = pricer.european_put_vega(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(gamma, gamma_fd, atol=2e-4, rtol=2e-3)
        torch.testing.assert_close(vega, vega_fd, atol=4e-2, rtol=2e-3)

    def test_observables_bundle_matches_individual_outputs(self) -> None:
        pricer = BlackScholesPricer(volatility=0.25, risk_free_rate=0.01)
        spot = torch.tensor([95.0, 100.0])
        strike = 100.0
        tau = torch.tensor([0.5, 1.0])

        observables = pricer.european_put_observables(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(observables.implied_vol, torch.full_like(spot, 0.25))
        torch.testing.assert_close(
            observables.price,
            pricer.european_put_price(
                spot=spot,
                strike=strike,
                time_to_maturity=tau,
            ),
        )
        torch.testing.assert_close(
            observables.delta,
            pricer.european_put_delta(
                spot=spot,
                strike=strike,
                time_to_maturity=tau,
            ),
        )
        torch.testing.assert_close(
            observables.gamma,
            pricer.european_put_gamma(
                spot=spot,
                strike=strike,
                time_to_maturity=tau,
            ),
        )
        torch.testing.assert_close(
            observables.vega,
            pricer.european_put_vega(
                spot=spot,
                strike=strike,
                time_to_maturity=tau,
            ),
        )

    def test_pricer_broadcasts_inputs(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2)
        spot = torch.tensor([90.0, 100.0, 110.0])
        strike = torch.tensor([[95.0], [105.0]])
        tau = torch.tensor([[0.5], [1.0]])

        price = pricer.european_put_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        delta = pricer.european_put_delta(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        self.assertEqual(price.shape, (2, 3))
        self.assertEqual(delta.shape, (2, 3))

    def test_expired_option_reduces_to_intrinsic_value_and_indicator_delta(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2)
        spot = torch.tensor([90.0, 110.0])
        strike = 100.0
        tau = torch.zeros(2)

        price = pricer.european_put_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        delta = pricer.european_put_delta(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(price, torch.tensor([10.0, 0.0]))
        torch.testing.assert_close(delta, torch.tensor([-1.0, 0.0]))

        gamma = pricer.european_put_gamma(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        vega = pricer.european_put_vega(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )
        torch.testing.assert_close(gamma, torch.zeros_like(spot))
        torch.testing.assert_close(vega, torch.zeros_like(spot))

    def test_implied_volatility_inversion_recovers_input_volatility(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2, risk_free_rate=0.01)
        spot = torch.tensor([90.0, 100.0, 110.0])
        strike = torch.tensor([95.0, 100.0, 105.0])
        tau = torch.tensor([0.25, 0.75, 1.5])
        volatility = torch.tensor([0.15, 0.25, 0.35])

        option_price = pricer.european_put_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=volatility,
        )
        implied_vol = pricer.implied_volatility_from_price(
            option_price=option_price,
            option_type="put",
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(implied_vol, volatility, atol=1e-5, rtol=1e-5)

    def test_down_and_out_put_reduces_to_vanilla_when_barrier_is_far_away(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2)
        spot = torch.tensor([95.0, 100.0, 105.0])
        tau = torch.full_like(spot, 0.25)

        vanilla_price = pricer.european_put_price(
            spot=spot,
            strike=100.0,
            time_to_maturity=tau,
        )
        barrier_price = pricer.down_and_out_put_price(
            spot=spot,
            strike=100.0,
            barrier=1.0,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(barrier_price, vanilla_price, atol=1e-5, rtol=1e-5)

    def test_down_and_out_put_price_vanishes_at_barrier(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2)
        spot = torch.tensor([90.0, 90.0001])
        tau = torch.full_like(spot, 0.25)

        barrier_price = pricer.down_and_out_put_price(
            spot=spot,
            strike=100.0,
            barrier=90.0,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(barrier_price[0], torch.tensor(0.0), atol=1e-6, rtol=0.0)
        self.assertLess(float(barrier_price[1].item()), 1e-3)

    def test_down_and_out_put_delta_matches_manual_finite_difference(self) -> None:
        pricer = BlackScholesPricer(volatility=0.2)
        spot = torch.tensor([95.0, 100.0, 110.0])
        tau = torch.full_like(spot, 0.25)
        epsilon = torch.tensor([1e-2, 1e-2, 1e-2])

        price_up = pricer.down_and_out_put_price(
            spot=spot + epsilon,
            strike=100.0,
            barrier=90.0,
            time_to_maturity=tau,
        )
        price_down = pricer.down_and_out_put_price(
            spot=spot - epsilon,
            strike=100.0,
            barrier=90.0,
            time_to_maturity=tau,
        )
        fd_delta = (price_up - price_down) / (2.0 * epsilon)

        delta = pricer.down_and_out_put_delta(
            spot=spot,
            strike=100.0,
            barrier=90.0,
            time_to_maturity=tau,
        )

        torch.testing.assert_close(delta, fd_delta, atol=2e-3, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
