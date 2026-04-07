from __future__ import annotations

import unittest
from types import SimpleNamespace

from omegaconf import OmegaConf
import torch

from experiments.down_and_out_put_architecture_robustness import (
    _benchmark_volatility,
    _config_from_hydra,
)
from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer, HestonPricingParameters
from reshedge.simulation.simulation_state import SimulationState


def _base_hydra_config() -> dict[str, object]:
    return {
        "objectives": ["mse", "entropic"],
        "architectures": [[32, 32], [64, 64]],
        "strike": 100.0,
        "barrier": 90.0,
        "benchmark_vol_mode": "market_implied",
        "premium_cache_path": "outputs/premium_cache/down_and_out_european_put.json",
        "premium_num_batches": 2,
        "premium_batch_size": 128,
        "premium_seed": 7000,
        "seed": 42,
        "device": "cpu",
        "spot": 100.0,
        "maturity": 0.25,
        "outer_mu": 0.0,
        "outer_v0": 0.04,
        "outer_kappa": 1.5,
        "outer_theta": 0.04,
        "outer_vol_of_vol": 0.5,
        "outer_rho": -0.7,
        "market_kappa": 1.8,
        "market_theta": 0.04,
        "market_vol_of_vol": 0.5,
        "market_rho": -0.7,
        "bs_reference_vol": 0.2,
        "risk_free_rate": 0.0,
        "transaction_cost_rate": 0.001,
        "max_abs_position": 2.0,
        "annual_hedge_frequency": 252,
        "bs_observation_mode": "constant_initial_implied_vol",
        "hidden_sizes": [64, 64],
        "include_bs_greeks": False,
        "deep_policy_architecture": "shared",
        "deep_include_inventory": True,
        "deep_include_implied_vol_feature": False,
        "residual_include_inventory": True,
        "residual_include_implied_vol_feature": False,
        "deep_init_checkpoint_path": None,
        "deep_volatility_feature": "none",
        "residual_volatility_feature": "none",
        "deep_pretraining_target": "none",
        "deep_pretraining_iterations": 0,
        "deep_pretraining_batch_size": None,
        "deep_pretraining_val_batch_size": None,
        "deep_pretraining_learning_rate": None,
        "deep_pretraining_inventory_uniform_bound": 0.0,
        "train_iterations": 10,
        "train_batch_size": 128,
        "val_batch_size": 256,
        "eval_batch_size": 512,
        "learning_rate": 1e-3,
        "objective": "mse",
        "risk_aversion": 1.0,
        "validate_every": 2,
        "early_stopping_patience": 3,
        "early_stopping_min_delta": 1e-3,
        "early_stopping_warmup": 2,
        "post_pretraining_scheduler_warmup_iterations": 0,
        "post_pretraining_checkpoint_warmup_iterations": 0,
        "post_pretraining_reload_best_checkpoint_on_lr_drop": True,
        "lr_decay_factor": 0.5,
        "lr_patience": 2,
        "min_learning_rate": 1e-5,
        "max_grad_norm": 2.0,
        "crn_refresh_freq": 4,
        "verbose": False,
        "reevaluation_num_batches": 1,
        "reevaluation_batch_size": 256,
        "reevaluation_seed_offset": 20000,
        "mlflow_experiment_name": "test",
        "mlflow_tracking_uri": None,
        "mlflow_run_name": None,
    }


class TestDownAndOutArchitectureConfig(unittest.TestCase):
    def test_config_parses_market_implied_benchmark_mode(self) -> None:
        cfg = OmegaConf.create(_base_hydra_config())

        parsed = _config_from_hydra(cfg)

        self.assertEqual(parsed.benchmark_vol_mode, "market_implied")
        self.assertEqual(parsed.architectures, ((32, 32), (64, 64)))


class TestDownAndOutBenchmarkVolatility(unittest.TestCase):
    def test_market_implied_mode_matches_explicit_heston_inversion(self) -> None:
        config = SimpleNamespace(maturity=1.0, bs_reference_vol=0.2)
        benchmark_config = SimpleNamespace(benchmark_vol_mode="market_implied")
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

        sigma = _benchmark_volatility(
            state=state,
            config=config,
            benchmark_config=benchmark_config,
            market_pricer=market_pricer,
            bs_pricer=bs_pricer,
            strike=100.0,
        )

        tau = torch.full_like(state.spot, 0.75)
        market_price = market_pricer.european_put_price(
            spot=state.spot,
            variance=state.variance,
            strike=100.0,
            time_to_maturity=tau,
        )
        implied_vol = bs_pricer.implied_volatility_from_price(
            option_price=market_price,
            option_type="put",
            spot=state.spot,
            strike=100.0,
            time_to_maturity=tau,
            initial_volatility=state.variance.sqrt(),
            max_iterations=32,
        )

        torch.testing.assert_close(sigma, implied_vol, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
