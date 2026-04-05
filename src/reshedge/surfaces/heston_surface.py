from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.heston import HestonPricer
from reshedge.simulation.simulation_result import SimulationResult
from reshedge.surfaces.base import QuotedSurfaceGenerator
from reshedge.surfaces.quoted_surface import (
    QuotedSurfacePath,
    QuotedSurfaceSnapshot,
    SurfaceGridDefinition,
)


@dataclass(slots=True)
class _NormalizedSurfaceCache:
    variance_grid: Tensor
    bucket_log_moneyness: Tensor
    bucket_total_variance: Tensor
    bucket_price_ratio: Tensor | None
    sorted_log_moneyness: Tensor
    sorted_total_variance: Tensor


class HestonSurfaceGenerator(QuotedSurfaceGenerator):
    """Generate rolling smile-bucket quotes from Heston spot/variance states."""

    def __init__(
        self,
        *,
        pricer: HestonPricer,
        surface_definition: SurfaceGridDefinition,
        strike_solver: BlackScholesPricer | None = None,
        strike_solver_iterations: int = 30,
        strike_solver_tolerance: float = 1e-4,
        strike_width_tolerance: float = 1e-4,
        use_variance_cache: bool = True,
        variance_cache_size: int = 129,
        variance_cache_max: float | None = None,
        store_option_prices: bool = False,
    ) -> None:
        super().__init__()
        if strike_solver_iterations <= 0:
            raise ValueError("strike_solver_iterations must be strictly positive.")
        if strike_solver_tolerance <= 0.0:
            raise ValueError("strike_solver_tolerance must be strictly positive.")
        if strike_width_tolerance <= 0.0:
            raise ValueError("strike_width_tolerance must be strictly positive.")
        if variance_cache_size <= 1:
            raise ValueError("variance_cache_size must be at least 2.")
        if variance_cache_max is not None and variance_cache_max <= 0.0:
            raise ValueError("variance_cache_max must be strictly positive when provided.")

        self.pricer = pricer
        self.surface_definition = surface_definition
        self.strike_solver = (
            BlackScholesPricer(volatility=0.2)
            if strike_solver is None
            else strike_solver
        )
        self.strike_solver_iterations = strike_solver_iterations
        self.strike_solver_tolerance = strike_solver_tolerance
        self.strike_width_tolerance = strike_width_tolerance
        self.use_variance_cache = use_variance_cache
        self.variance_cache_size = variance_cache_size
        self.variance_cache_max = variance_cache_max
        self.store_option_prices = store_option_prices
        self._variance_cache: _NormalizedSurfaceCache | None = None

    def generate(self, simulated: SimulationResult) -> QuotedSurfacePath:
        if simulated.variance is None:
            raise RuntimeError("simulated.variance is required for Heston surface generation.")

        batch_size, num_times = simulated.spot.shape
        snapshot = self.quote_snapshot(
            spot=simulated.spot.reshape(-1),
            variance=simulated.variance.reshape(-1),
        )
        n_tenors = self.surface_definition.num_tenors()
        n_buckets = self.surface_definition.num_buckets()
        reshape = (batch_size, num_times, n_tenors, n_buckets)
        return QuotedSurfacePath(
            definition=self.surface_definition,
            strikes=snapshot.strikes.reshape(reshape),
            implied_vols=snapshot.implied_vols.reshape(reshape),
            total_variance=snapshot.total_variance.reshape(reshape),
            option_prices=(
                None
                if snapshot.option_prices is None
                else snapshot.option_prices.reshape(reshape)
            ),
            sorted_log_moneyness=(
                None
                if snapshot.sorted_log_moneyness is None
                else snapshot.sorted_log_moneyness.reshape(reshape)
            ),
            sorted_total_variance=(
                None
                if snapshot.sorted_total_variance is None
                else snapshot.sorted_total_variance.reshape(reshape)
            ),
        )

    def snapshot_at_time(
        self,
        simulated: SimulationResult,
        index: int,
    ) -> QuotedSurfaceSnapshot:
        if simulated.variance is None:
            raise RuntimeError("simulated.variance is required for Heston surface generation.")
        if index < 0 or index >= simulated.spot.shape[1]:
            raise IndexError(f"time index {index} is out of bounds for {simulated.spot.shape[1]} slices.")
        return self.quote_snapshot(
            spot=simulated.spot[:, index],
            variance=simulated.variance[:, index],
        )

    def quote_snapshot(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
    ) -> QuotedSurfaceSnapshot:
        if torch.any(spot <= 0.0):
            raise ValueError("spot must be strictly positive.")
        if torch.any(variance < 0.0):
            raise ValueError("variance must be non-negative.")

        spot_tensor, variance_tensor = torch.broadcast_tensors(spot, variance)
        flat_spot = spot_tensor.reshape(-1)
        flat_variance = variance_tensor.reshape(-1)
        batch_shape = spot_tensor.shape + (
            self.surface_definition.num_tenors(),
            self.surface_definition.num_buckets(),
        )

        if self.use_variance_cache and flat_variance.numel() > 0:
            cache = self._ensure_variance_cache(
                max_variance=float(flat_variance.max().item()),
                device=flat_spot.device,
                dtype=flat_spot.dtype,
            )
            snapshot = self._quote_snapshot_from_cache(
                spot=flat_spot,
                variance=flat_variance,
                cache=cache,
            )
        else:
            snapshot = self._quote_snapshot_exact(
                spot=flat_spot,
                variance=flat_variance,
            )

        return QuotedSurfaceSnapshot(
            definition=self.surface_definition,
            strikes=snapshot.strikes.reshape(batch_shape),
            implied_vols=snapshot.implied_vols.reshape(batch_shape),
            total_variance=snapshot.total_variance.reshape(batch_shape),
            option_prices=(
                None
                if snapshot.option_prices is None
                else snapshot.option_prices.reshape(batch_shape)
            ),
            sorted_log_moneyness=(
                None
                if snapshot.sorted_log_moneyness is None
                else snapshot.sorted_log_moneyness.reshape(batch_shape)
            ),
            sorted_total_variance=(
                None
                if snapshot.sorted_total_variance is None
                else snapshot.sorted_total_variance.reshape(batch_shape)
            ),
        )

    def _quote_snapshot_from_cache(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        cache: _NormalizedSurfaceCache,
    ) -> QuotedSurfaceSnapshot:
        bucket_log_moneyness = self._interpolate_variance_table(
            variance_grid=cache.variance_grid,
            table=cache.bucket_log_moneyness,
            target_variance=variance,
        )
        total_variance = self._interpolate_variance_table(
            variance_grid=cache.variance_grid,
            table=cache.bucket_total_variance,
            target_variance=variance,
        )
        tenors = self.surface_definition.tenors.to(device=spot.device, dtype=spot.dtype)
        tenor_grid = tenors.reshape(1, -1, 1)
        implied_vols = torch.sqrt((total_variance / tenor_grid).clamp_min(0.0))
        strikes = spot.unsqueeze(-1).unsqueeze(-1) * torch.exp(bucket_log_moneyness)
        option_prices = None
        if self.store_option_prices and cache.bucket_price_ratio is not None:
            option_prices = spot.unsqueeze(-1).unsqueeze(-1) * self._interpolate_variance_table(
                variance_grid=cache.variance_grid,
                table=cache.bucket_price_ratio,
                target_variance=variance,
            )

        return QuotedSurfaceSnapshot(
            definition=self.surface_definition,
            strikes=strikes,
            implied_vols=implied_vols,
            total_variance=total_variance,
            option_prices=option_prices,
            sorted_log_moneyness=self._interpolate_variance_table(
                variance_grid=cache.variance_grid,
                table=cache.sorted_log_moneyness,
                target_variance=variance,
            ),
            sorted_total_variance=self._interpolate_variance_table(
                variance_grid=cache.variance_grid,
                table=cache.sorted_total_variance,
                target_variance=variance,
            ),
        )

    def _quote_snapshot_exact(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
    ) -> QuotedSurfaceSnapshot:
        n_states = spot.numel()
        n_tenors = self.surface_definition.num_tenors()
        n_buckets = self.surface_definition.num_buckets()
        dtype = spot.dtype
        device = spot.device

        strikes = torch.empty((n_states, n_tenors, n_buckets), device=device, dtype=dtype)
        implied_vols = torch.empty_like(strikes)
        total_variance = torch.empty_like(strikes)
        option_prices = (
            torch.empty_like(strikes)
            if self.store_option_prices
            else None
        )

        tenors = self.surface_definition.tenors.to(device=device, dtype=dtype)
        signed_delta_buckets = self.surface_definition.signed_delta_buckets.to(
            device=device,
            dtype=dtype,
        )
        zero_bucket = torch.zeros((), device=device, dtype=dtype)

        for tenor_idx, tenor in enumerate(tenors):
            tau = torch.full_like(spot, tenor)

            is_atm = torch.isclose(signed_delta_buckets, zero_bucket)
            put_indices = torch.nonzero(signed_delta_buckets < 0.0, as_tuple=False).reshape(-1)
            call_indices = torch.nonzero(signed_delta_buckets > 0.0, as_tuple=False).reshape(-1)
            atm_indices = torch.nonzero(is_atm, as_tuple=False).reshape(-1)

            if atm_indices.numel() > 0:
                atm_strike = spot.unsqueeze(-1).expand(-1, atm_indices.numel())
                atm_price = self._price_option_grid(
                    option_type="call",
                    spot=spot,
                    variance=variance,
                    strike=atm_strike,
                    tau=tau,
                )
                atm_implied_vol = self.strike_solver.implied_volatility_from_price(
                    option_price=atm_price,
                    option_type="call",
                    spot=spot.unsqueeze(-1),
                    strike=atm_strike,
                    time_to_maturity=tau.unsqueeze(-1),
                )
                atm_total_variance = atm_implied_vol.square() * tau.unsqueeze(-1)
                strikes[:, tenor_idx, atm_indices] = atm_strike
                implied_vols[:, tenor_idx, atm_indices] = atm_implied_vol
                total_variance[:, tenor_idx, atm_indices] = atm_total_variance
                if option_prices is not None:
                    option_prices[:, tenor_idx, atm_indices] = atm_price

            if put_indices.numel() > 0:
                put_strikes, put_prices, put_implied_vols, put_total_variance = (
                    self._solve_bucket_strikes(
                        spot=spot,
                        variance=variance,
                        tau=tau,
                        target_deltas=signed_delta_buckets[put_indices],
                        option_type="put",
                    )
                )
                strikes[:, tenor_idx, put_indices] = put_strikes
                implied_vols[:, tenor_idx, put_indices] = put_implied_vols
                total_variance[:, tenor_idx, put_indices] = put_total_variance
                if option_prices is not None:
                    option_prices[:, tenor_idx, put_indices] = put_prices

            if call_indices.numel() > 0:
                call_strikes, call_prices, call_implied_vols, call_total_variance = (
                    self._solve_bucket_strikes(
                        spot=spot,
                        variance=variance,
                        tau=tau,
                        target_deltas=signed_delta_buckets[call_indices],
                        option_type="call",
                    )
                )
                strikes[:, tenor_idx, call_indices] = call_strikes
                implied_vols[:, tenor_idx, call_indices] = call_implied_vols
                total_variance[:, tenor_idx, call_indices] = call_total_variance
                if option_prices is not None:
                    option_prices[:, tenor_idx, call_indices] = call_prices

        log_moneyness = torch.log(strikes / spot.unsqueeze(-1).unsqueeze(-1))
        sorted_log_moneyness, order = torch.sort(log_moneyness, dim=-1)
        sorted_total_variance = torch.gather(total_variance, dim=-1, index=order)
        return QuotedSurfaceSnapshot(
            definition=self.surface_definition,
            strikes=strikes,
            implied_vols=implied_vols,
            total_variance=total_variance,
            option_prices=option_prices,
            sorted_log_moneyness=sorted_log_moneyness,
            sorted_total_variance=sorted_total_variance,
        )

    def _solve_bucket_strikes(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        tau: Tensor,
        target_deltas: Tensor,
        option_type: str,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        target = target_deltas.reshape(1, -1).expand(spot.shape[0], -1)
        low = torch.full_like(target, -2.5)
        high = torch.full_like(target, 2.5)

        for _ in range(self.strike_solver_iterations):
            candidate = 0.5 * (low + high)
            error = self._bucket_delta_error(
                spot=spot,
                variance=variance,
                tau=tau,
                log_moneyness=candidate,
                target=target,
                option_type=option_type,
            )
            done = (error.abs() <= self.strike_solver_tolerance) | (
                (high - low).abs() <= self.strike_width_tolerance
            )
            if torch.all(done):
                low = candidate
                high = candidate
                break

            need_higher_strike = error > 0.0
            low = torch.where(need_higher_strike, candidate, low)
            high = torch.where(~need_higher_strike, candidate, high)

        final_log_moneyness = 0.5 * (low + high)
        strike = spot.unsqueeze(-1) * torch.exp(final_log_moneyness)
        price = self._price_option_grid(
            option_type=option_type,
            spot=spot,
            variance=variance,
            strike=strike,
            tau=tau,
        )
        tau_grid = tau.unsqueeze(-1).expand_as(strike)
        implied_vol = self.strike_solver.implied_volatility_from_price(
            option_price=price,
            option_type=option_type,
            spot=spot.unsqueeze(-1),
            strike=strike,
            time_to_maturity=tau_grid,
        )
        total_variance = implied_vol.square() * tau_grid
        return strike, price, implied_vol, total_variance

    def _bucket_delta_error(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        tau: Tensor,
        log_moneyness: Tensor,
        target: Tensor,
        option_type: str,
    ) -> Tensor:
        strike = spot.unsqueeze(-1) * torch.exp(log_moneyness)
        tau_grid = tau.unsqueeze(-1).expand_as(strike)
        price = self._price_option_grid(
            option_type=option_type,
            spot=spot,
            variance=variance,
            strike=strike,
            tau=tau,
        )
        implied_vol = self.strike_solver.implied_volatility_from_price(
            option_price=price,
            option_type=option_type,
            spot=spot.unsqueeze(-1),
            strike=strike,
            time_to_maturity=tau_grid,
        )
        if option_type == "put":
            delta = self.strike_solver.european_put_delta(
                spot=spot.unsqueeze(-1),
                strike=strike,
                time_to_maturity=tau_grid,
                volatility=implied_vol,
            )
        else:
            delta = self.strike_solver.european_call_delta(
                spot=spot.unsqueeze(-1),
                strike=strike,
                time_to_maturity=tau_grid,
                volatility=implied_vol,
            )
        return delta - target

    def _price_option_grid(
        self,
        *,
        option_type: str,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor,
        tau: Tensor,
    ) -> Tensor:
        if strike.ndim > spot.ndim:
            if option_type == "put":
                return self.pricer.european_put_price_for_strikes(
                    spot=spot,
                    variance=variance,
                    strike=strike,
                    time_to_maturity=tau,
                )
            return self.pricer.european_call_price_for_strikes(
                spot=spot,
                variance=variance,
                strike=strike,
                time_to_maturity=tau,
            )
        if option_type == "put":
            return self.pricer.european_put_price(
                spot=spot,
                variance=variance,
                strike=strike,
                time_to_maturity=tau,
            )
        return self.pricer.european_call_price(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=tau,
        )

    def _ensure_variance_cache(
        self,
        *,
        max_variance: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> _NormalizedSurfaceCache:
        cache = self._variance_cache
        if cache is not None:
            cache_max = float(cache.variance_grid[-1].item())
            if (
                cache.variance_grid.device == device
                and cache.variance_grid.dtype == dtype
                and max_variance <= cache_max
            ):
                return cache

        if self.variance_cache_max is not None:
            upper = self.variance_cache_max
        elif cache is None:
            upper = max(0.25, 1.1 * max_variance)
        else:
            upper = max(1.1 * max_variance, 1.5 * float(cache.variance_grid[-1].item()))
        upper = max(upper, 1e-4)

        variance_grid = torch.linspace(
            0.0,
            upper,
            steps=self.variance_cache_size,
            device=device,
            dtype=dtype,
        )
        reference_spot = torch.ones_like(variance_grid)
        reference_surface = self._quote_snapshot_exact(
            spot=reference_spot,
            variance=variance_grid,
        )
        self._variance_cache = _NormalizedSurfaceCache(
            variance_grid=variance_grid,
            bucket_log_moneyness=torch.log(reference_surface.strikes),
            bucket_total_variance=reference_surface.total_variance,
            bucket_price_ratio=reference_surface.option_prices,
            sorted_log_moneyness=reference_surface.sorted_log_moneyness
            if reference_surface.sorted_log_moneyness is not None
            else torch.log(reference_surface.strikes),
            sorted_total_variance=reference_surface.sorted_total_variance
            if reference_surface.sorted_total_variance is not None
            else reference_surface.total_variance,
        )
        return self._variance_cache

    def _interpolate_variance_table(
        self,
        *,
        variance_grid: Tensor,
        table: Tensor,
        target_variance: Tensor,
    ) -> Tensor:
        target = target_variance.clamp(min=variance_grid[0], max=variance_grid[-1])
        right_index = torch.searchsorted(variance_grid, target).clamp(
            min=1,
            max=variance_grid.numel() - 1,
        )
        left_index = right_index - 1

        left_grid = variance_grid[left_index]
        right_grid = variance_grid[right_index]
        left_value = table[left_index]
        right_value = table[right_index]
        denominator = (right_grid - left_grid).clamp_min(torch.finfo(table.dtype).eps)
        weight = ((target - left_grid) / denominator).reshape(-1, 1, 1)
        return left_value + weight * (right_value - left_value)
