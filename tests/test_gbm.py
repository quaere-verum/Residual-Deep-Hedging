from __future__ import annotations

import unittest

import torch

from reshedge.markets.gbm import GBMModel, GBMParameters
from reshedge.simulation.simulation_grid import SimulationGrid


class TestSimulationGrid(unittest.TestCase):
    def test_grid_must_be_strictly_increasing(self) -> None:
        with self.assertRaises(ValueError):
            SimulationGrid(time_grid=torch.tensor([0.0, 0.5, 0.5]))

    def test_find_times_in_grid_returns_matching_indices(self) -> None:
        grid = SimulationGrid(time_grid=torch.tensor([0.0, 0.25, 0.5, 1.0]))
        query = torch.tensor([0.25, 1.0])
        expected = torch.tensor([1, 3])

        actual = grid.find_times_in_grid(query)

        torch.testing.assert_close(actual, expected)


class TestGBMModel(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = SimulationGrid(time_grid=torch.linspace(0.0, 1.0, 9))
        self.parameters = GBMParameters(s0=100.0, mu=0.05, sigma=0.2)

    def test_bind_requires_grid_starting_at_zero(self) -> None:
        model = GBMModel(self.parameters)
        bad_grid = SimulationGrid(time_grid=torch.tensor([0.1, 0.5, 1.0]))

        with self.assertRaises(ValueError):
            model.bind(bad_grid)

    def test_simulate_requires_bind(self) -> None:
        model = GBMModel(self.parameters)

        with self.assertRaises(RuntimeError):
            model.simulate(batch_size=16)

    def test_simulation_shapes_and_initial_values(self) -> None:
        model = GBMModel(self.parameters)
        model.bind(self.grid)

        result = model.simulate(batch_size=32, generator=torch.Generator().manual_seed(123))

        self.assertEqual(result.spot.shape, (32, self.grid.num_times()))
        self.assertEqual(result.log_spot.shape, (32, self.grid.num_times()))
        self.assertEqual(result.log_returns.shape, (32, self.grid.num_times() - 1))
        self.assertEqual(result.variance.shape, (32, self.grid.num_times()))
        torch.testing.assert_close(
            result.spot[:, 0],
            torch.full((32,), self.parameters.s0),
            atol=0.0,
            rtol=0.0,
        )

    def test_terminal_log_spot_matches_theoretical_moments(self) -> None:
        model = GBMModel(self.parameters)
        model.bind(self.grid)

        batch_size = 40_000
        result = model.simulate(
            batch_size=batch_size,
            generator=torch.Generator().manual_seed(7),
        )

        terminal_log_spot = result.log_spot[:, -1]
        maturity = float(self.grid.time_grid[-1].item())
        theoretical_mean = (
            torch.log(torch.tensor(self.parameters.s0))
            + (self.parameters.mu - 0.5 * self.parameters.sigma**2) * maturity
        )
        theoretical_variance = torch.tensor(self.parameters.sigma**2 * maturity)

        sample_mean = terminal_log_spot.mean()
        sample_variance = terminal_log_spot.var(unbiased=True)

        torch.testing.assert_close(sample_mean, theoretical_mean, atol=7e-3, rtol=0.0)
        torch.testing.assert_close(
            sample_variance,
            theoretical_variance,
            atol=7e-3,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
