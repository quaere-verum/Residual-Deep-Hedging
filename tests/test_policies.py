from __future__ import annotations

import unittest

import torch

from reshedge.policies.bs_delta import BSDeltaPolicy
from reshedge.policies.deep_policy import DeepPolicy, TimeIndexedDeepPolicy
from reshedge.policies.features import StateFeatureBuilder
from reshedge.policies.residual_policy import ResidualPolicy
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.simulation.simulation_state import SimulationState


class TestStateFeatureBuilder(unittest.TestCase):
    def test_builds_expected_feature_vector(self) -> None:
        builder = StateFeatureBuilder(
            strike=100.0,
            maturity=1.0,
            volatility_feature="variance",
            bs_observables=("delta", "gamma"),
        )
        state = SimulationState(
            spot=torch.tensor([110.0, 90.0]),
            inventory=torch.tensor([0.5, -0.25]),
            variance=torch.tensor([0.04, 0.09]),
            bs_delta=torch.tensor([-0.1, -0.8]),
            bs_gamma=torch.tensor([0.02, 0.03]),
            t=0.25,
        )

        features = builder.build(state)

        expected = torch.tensor(
            [
                [torch.log(torch.tensor(1.1)), 0.75, 0.5, 0.2, -0.1, 0.02],
                [torch.log(torch.tensor(0.9)), 0.75, -0.25, 0.3, -0.8, 0.03],
            ]
        )
        torch.testing.assert_close(features, expected)

    def test_realized_vol_feature_uses_log_return_and_dt(self) -> None:
        builder = StateFeatureBuilder(
            strike=100.0,
            maturity=1.0,
            include_inventory=False,
            volatility_feature="realized_vol",
        )
        state = SimulationState(
            spot=torch.tensor([100.0]),
            log_return=torch.tensor([0.1]),
            t_prev=0.0,
            t=0.25,
        )

        features = builder.build(state)

        torch.testing.assert_close(features, torch.tensor([[0.0, 0.75, 0.2]]))

    def test_can_build_features_from_bs_observables_only(self) -> None:
        builder = StateFeatureBuilder(
            strike=100.0,
            maturity=1.0,
            include_log_moneyness=False,
            include_time_to_maturity=False,
            include_inventory=False,
            volatility_feature="none",
            bs_observables=("delta", "gamma", "vega"),
        )
        state = SimulationState(
            spot=torch.tensor([100.0, 105.0]),
            bs_delta=torch.tensor([-0.5, -0.35]),
            bs_gamma=torch.tensor([0.02, 0.018]),
            bs_vega=torch.tensor([35.0, 32.0]),
        )

        features = builder.build(state)

        expected = torch.tensor(
            [
                [-0.5, 0.02, 35.0],
                [-0.35, 0.018, 32.0],
            ]
        )
        torch.testing.assert_close(features, expected)

    def test_can_include_barrier_alive_flag(self) -> None:
        builder = StateFeatureBuilder(
            strike=100.0,
            maturity=1.0,
            include_log_moneyness=False,
            include_time_to_maturity=False,
            include_inventory=False,
            include_barrier_alive=True,
        )
        state = SimulationState(
            spot=torch.tensor([100.0, 105.0]),
            barrier_alive=torch.tensor([1.0, 0.0]),
        )

        features = builder.build(state)

        torch.testing.assert_close(features, torch.tensor([[1.0], [0.0]]))


class TestPolicies(unittest.TestCase):
    def setUp(self) -> None:
        self.pricer = BlackScholesPricer(volatility=0.2)
        tau = torch.full((2,), 0.75)
        bs_observables = self.pricer.european_put_observables(
            spot=torch.tensor([95.0, 105.0]),
            strike=100.0,
            time_to_maturity=tau,
        )
        self.state = SimulationState(
            spot=torch.tensor([95.0, 105.0]),
            inventory=torch.tensor([0.0, 0.5]),
            variance=torch.tensor([0.04, 0.04]),
            bs_implied_vol=bs_observables.implied_vol,
            bs_price=bs_observables.price,
            bs_delta=bs_observables.delta,
            bs_gamma=bs_observables.gamma,
            bs_vega=bs_observables.vega,
            t=0.25,
        )

    def test_bs_delta_policy_reads_delta_from_state(self) -> None:
        policy = BSDeltaPolicy()

        hedge = policy(self.state)
        expected = self.state.bs_delta

        torch.testing.assert_close(hedge, expected)

    def test_deep_policy_returns_batched_output_with_optional_limit(self) -> None:
        torch.manual_seed(0)
        builder = StateFeatureBuilder(
            strike=100.0,
            maturity=1.0,
            bs_observables=("delta", "gamma", "vega"),
        )
        policy = DeepPolicy(
            feature_builder=builder,
            hidden_sizes=(16, 16),
            position_limit=1.5,
        )

        hedge = policy(self.state)

        self.assertEqual(hedge.shape, (2,))
        self.assertTrue(torch.all(hedge.abs() <= 1.5 + 1e-6))

    def test_residual_policy_reduces_to_bs_when_zero_initialized(self) -> None:
        builder = StateFeatureBuilder(strike=100.0, maturity=1.0)
        benchmark = BSDeltaPolicy()
        policy = ResidualPolicy(
            benchmark_policy=benchmark,
            feature_builder=builder,
            hidden_sizes=(8,),
            zero_init_output=True,
        )

        hedge = policy(self.state)
        expected = benchmark(self.state)

        torch.testing.assert_close(hedge, expected)

    def test_time_indexed_deep_policy_uses_matching_network_for_state_time(self) -> None:
        builder = StateFeatureBuilder(strike=100.0, maturity=1.0, include_inventory=False)
        decision_times = torch.tensor([0.0, 0.5], dtype=torch.float32)
        policy = TimeIndexedDeepPolicy(
            feature_builder=builder,
            decision_times=decision_times,
            hidden_sizes=(4,),
            position_limit=None,
        )

        with torch.no_grad():
            for parameter in policy.networks[0].parameters():
                parameter.zero_()
            for parameter in policy.networks[1].parameters():
                parameter.zero_()
            policy.networks[0][-1].bias.fill_(0.25)
            policy.networks[1][-1].bias.fill_(-0.75)

        state_0 = SimulationState(spot=torch.tensor([100.0]), t=0.0)
        state_1 = SimulationState(spot=torch.tensor([100.0]), t=0.5)

        hedge_0 = policy(state_0)
        hedge_1 = policy(state_1)

        torch.testing.assert_close(hedge_0, torch.tensor([0.25]))
        torch.testing.assert_close(hedge_1, torch.tensor([-0.75]))


if __name__ == "__main__":
    unittest.main()
