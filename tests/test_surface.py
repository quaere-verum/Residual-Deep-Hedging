from __future__ import annotations

import unittest

import torch

from reshedge.evaluation.benchmark import (
    make_surface_interpolated_black_scholes_state_enricher,
)
from reshedge.markets.heston import HestonModel, HestonSimulationParameters
from reshedge.markets.quoted import SurfaceAugmentedMarketModel
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_state import SimulationState
from reshedge.surfaces.heston_surface import HestonSurfaceGenerator
from reshedge.surfaces.quoted_surface import (
    LazyQuotedSurfacePath,
    QuotedSurfaceSnapshot,
    SurfaceGridDefinition,
)


class TestHestonSurfaceGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.surface_definition = SurfaceGridDefinition(
            tenors=torch.tensor([0.25, 0.5]),
            signed_delta_buckets=torch.tensor([-0.10, -0.25, 0.0, 0.25, 0.10]),
        )
        self.pricer = HestonPricer(
            HestonPricingParameters(
                kappa=1.8,
                theta=0.04,
                vol_of_vol=0.5,
                rho=-0.7,
            ),
            integration_order=32,
            integration_upper_bound=60.0,
        )
        self.generator = HestonSurfaceGenerator(
            pricer=self.pricer,
            surface_definition=self.surface_definition,
            strike_solver_iterations=12,
        )

    def test_quote_snapshot_has_expected_shape_and_atm_bucket(self) -> None:
        spot = torch.tensor([95.0, 105.0])
        variance = torch.tensor([0.03, 0.05])

        surface = self.generator.quote_snapshot(spot=spot, variance=variance)

        self.assertEqual(surface.strikes.shape, (2, 2, 5))
        self.assertEqual(surface.implied_vols.shape, (2, 2, 5))
        self.assertEqual(surface.total_variance.shape, (2, 2, 5))
        torch.testing.assert_close(
            surface.strikes[:, :, 2],
            spot.unsqueeze(-1).expand(-1, 2),
            atol=1e-5,
            rtol=0.0,
        )
        self.assertTrue(torch.all(surface.implied_vols > 0.0))

    def test_surface_augmented_model_attaches_quotes(self) -> None:
        base_model = HestonModel(
            HestonSimulationParameters(
                s0=100.0,
                v0=0.04,
                mu=0.0,
                kappa=1.5,
                theta=0.04,
                vol_of_vol=0.5,
                rho=-0.7,
            )
        )
        model = SurfaceAugmentedMarketModel(
            base_model=base_model,
            surface_generator=self.generator,
        )
        grid = SimulationGrid(time_grid=torch.tensor([0.0, 0.25, 0.5]))
        model.bind(grid)

        result = model.simulate(
            batch_size=4,
            generator=torch.Generator().manual_seed(7),
        )

        self.assertIsNotNone(result.quoted_surface)
        assert result.quoted_surface is not None
        self.assertIsInstance(result.quoted_surface, LazyQuotedSurfacePath)
        self.assertEqual(result.quoted_surface.strikes.shape, (4, 3, 2, 5))

    def test_multi_strike_heston_pricing_matches_pointwise_prices(self) -> None:
        spot = torch.tensor([95.0, 105.0])
        variance = torch.tensor([0.03, 0.05])
        tau = torch.tensor([0.25, 0.5])
        strikes = torch.tensor(
            [
                [85.0, 95.0, 105.0],
                [95.0, 105.0, 115.0],
            ]
        )

        multi_call = self.pricer.european_call_price_for_strikes(
            spot=spot,
            variance=variance,
            strike=strikes,
            time_to_maturity=tau,
        )
        pointwise_call = torch.stack(
            [
                self.pricer.european_call_price(
                    spot=spot,
                    variance=variance,
                    strike=strikes[:, bucket_idx],
                    time_to_maturity=tau,
                )
                for bucket_idx in range(strikes.shape[1])
            ],
            dim=-1,
        )

        torch.testing.assert_close(multi_call, pointwise_call, atol=1e-5, rtol=1e-5)

    def test_cached_surface_snapshot_matches_exact_solver_closely(self) -> None:
        exact_generator = HestonSurfaceGenerator(
            pricer=self.pricer,
            surface_definition=self.surface_definition,
            strike_solver_iterations=12,
            use_variance_cache=False,
        )
        cached_generator = HestonSurfaceGenerator(
            pricer=self.pricer,
            surface_definition=self.surface_definition,
            strike_solver_iterations=12,
            use_variance_cache=True,
            variance_cache_size=65,
        )
        spot = torch.tensor([92.0, 100.0, 108.0])
        variance = torch.tensor([0.025, 0.04, 0.055])

        exact_surface = exact_generator.quote_snapshot(spot=spot, variance=variance)
        cached_surface = cached_generator.quote_snapshot(spot=spot, variance=variance)

        torch.testing.assert_close(
            cached_surface.strikes,
            exact_surface.strikes,
            atol=5e-2,
            rtol=5e-3,
        )
        torch.testing.assert_close(
            cached_surface.total_variance,
            exact_surface.total_variance,
            atol=5e-3,
            rtol=5e-2,
        )


class TestSurfaceStateEnricher(unittest.TestCase):
    def test_surface_interpolated_enricher_recovers_constant_local_vol(self) -> None:
        definition = SurfaceGridDefinition(
            tenors=torch.tensor([0.25, 0.5]),
            signed_delta_buckets=torch.tensor([-0.10, -0.25, 0.0, 0.25, 0.10]),
        )
        spot = torch.tensor([100.0, 100.0])
        strikes = torch.tensor(
            [
                [[90.0, 95.0, 100.0, 105.0, 110.0], [90.0, 95.0, 100.0, 105.0, 110.0]],
                [[90.0, 95.0, 100.0, 105.0, 110.0], [90.0, 95.0, 100.0, 105.0, 110.0]],
            ]
        )
        implied_vols = torch.full_like(strikes, 0.2)
        tenors = definition.tenors.reshape(1, -1, 1)
        total_variance = implied_vols.square() * tenors
        surface = QuotedSurfaceSnapshot(
            definition=definition,
            strikes=strikes,
            option_prices=torch.zeros_like(strikes),
            implied_vols=implied_vols,
            total_variance=total_variance,
        )
        state = SimulationState(
            spot=spot,
            quoted_surface=surface,
            t=0.25,
        )
        enricher = make_surface_interpolated_black_scholes_state_enricher(
            pricer=BlackScholesPricer(volatility=0.1),
            strike=100.0,
            maturity=0.5,
        )

        enriched = enricher(state)

        self.assertIs(enriched, state)
        assert state.bs_implied_vol is not None
        torch.testing.assert_close(
            state.bs_implied_vol,
            torch.full_like(spot, 0.2),
            atol=1e-5,
            rtol=0.0,
        )
        self.assertIsNotNone(state.bs_delta)
        self.assertIsNotNone(state.bs_gamma)
        self.assertIsNotNone(state.bs_vega)


if __name__ == "__main__":
    unittest.main()
