from __future__ import annotations

import unittest

import torch

from reshedge.products.european_put import EuropeanPut
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class TestEuropeanPut(unittest.TestCase):
    def test_timegrid_contains_only_maturity(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=100.0)

        timegrid = product.get_timegrid()

        torch.testing.assert_close(timegrid.time_grid, torch.tensor([1.0]))

    def test_bind_requires_maturity_to_be_present(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=100.0)
        bad_grid = SimulationGrid(time_grid=torch.tensor([0.0, 0.5, 0.75]))

        with self.assertRaises(ValueError):
            product.bind(bad_grid)

    def test_payoff_uses_terminal_spot_at_maturity_index(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=100.0)
        grid = SimulationGrid(time_grid=torch.tensor([0.0, 0.5, 1.0]))
        product.bind(grid)

        simulated = SimulationResult(
            spot=torch.tensor(
                [
                    [100.0, 90.0, 80.0],
                    [100.0, 105.0, 120.0],
                    [100.0, 98.0, 100.0],
                ]
            )
        )

        payoff = product.compute_payoff(simulated)

        expected = torch.tensor([20.0, 0.0, 0.0])
        torch.testing.assert_close(payoff, expected)

    def test_compute_payoff_requires_bind(self) -> None:
        product = EuropeanPut(maturity=1.0, strike=100.0)
        simulated = SimulationResult(spot=torch.tensor([[100.0, 95.0]]))

        with self.assertRaises(RuntimeError):
            product.compute_payoff(simulated)


if __name__ == "__main__":
    unittest.main()
