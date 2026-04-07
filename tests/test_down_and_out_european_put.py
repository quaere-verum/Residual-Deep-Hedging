from __future__ import annotations

import unittest

import torch

from reshedge.products.down_and_out_european_put import DownAndOutEuropeanPut
from reshedge.simulation.simulation_grid import SimulationGrid
from reshedge.simulation.simulation_result import SimulationResult


class TestDownAndOutEuropeanPut(unittest.TestCase):
    def test_timegrid_contains_only_maturity(self) -> None:
        product = DownAndOutEuropeanPut(maturity=0.25, strike=100.0, barrier=90.0)

        timegrid = product.get_timegrid()

        torch.testing.assert_close(timegrid.time_grid, torch.tensor([0.25]))

    def test_payoff_zeroes_out_paths_that_touch_barrier(self) -> None:
        product = DownAndOutEuropeanPut(maturity=1.0, strike=100.0, barrier=90.0)
        grid = SimulationGrid(time_grid=torch.tensor([0.0, 0.5, 1.0]))
        product.bind(grid)

        simulated = SimulationResult(
            spot=torch.tensor(
                [
                    [100.0, 95.0, 92.0],
                    [100.0, 85.0, 95.0],
                    [100.0, 92.0, 120.0],
                ]
            )
        )

        payoff = product.compute_payoff(simulated)

        expected = torch.tensor([8.0, 0.0, 0.0])
        torch.testing.assert_close(payoff, expected)

    def test_bind_requires_maturity_to_be_present(self) -> None:
        product = DownAndOutEuropeanPut(maturity=1.0, strike=100.0, barrier=90.0)
        bad_grid = SimulationGrid(time_grid=torch.tensor([0.0, 0.5, 0.75]))

        with self.assertRaises(ValueError):
            product.bind(bad_grid)


if __name__ == "__main__":
    unittest.main()
