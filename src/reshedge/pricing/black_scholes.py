from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor

from reshedge.pricing.base import InnerPricer

OptionType = Literal["call", "put"]


def _as_tensor(
    value: Tensor | float,
    *,
    reference: Tensor,
) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(device=reference.device, dtype=reference.dtype)
    return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)


def _standard_normal_cdf(x: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _standard_normal_pdf(x: Tensor) -> Tensor:
    return torch.exp(-0.5 * x.square()) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class BlackScholesPutObservables:
    implied_vol: Tensor
    price: Tensor
    delta: Tensor
    gamma: Tensor
    vega: Tensor


class BlackScholesPricer(InnerPricer):
    """Vectorized Black-Scholes benchmark pricer for European vanilla options."""

    def __init__(
        self,
        *,
        volatility: float,
        risk_free_rate: float = 0.0,
        dividend_yield: float = 0.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if volatility < 0.0:
            raise ValueError("volatility must be non-negative.")

        self.register_buffer("volatility", torch.tensor(volatility, dtype=dtype))
        self.register_buffer("risk_free_rate", torch.tensor(risk_free_rate, dtype=dtype))
        self.register_buffer("dividend_yield", torch.tensor(dividend_yield, dtype=dtype))

    def _resolve_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if torch.any(spot <= 0.0):
            raise ValueError("spot must be strictly positive.")
        if torch.any(time_to_maturity < 0.0):
            raise ValueError("time_to_maturity must be non-negative.")

        strike_tensor = _as_tensor(strike, reference=spot)
        if torch.any(strike_tensor <= 0.0):
            raise ValueError("strike must be strictly positive.")

        tau_tensor = _as_tensor(time_to_maturity, reference=spot)
        vol_tensor = (
            self.volatility.to(device=spot.device, dtype=spot.dtype).expand_as(spot)
            if volatility is None
            else _as_tensor(volatility, reference=spot)
        )
        if torch.any(vol_tensor < 0.0):
            raise ValueError("volatility must be non-negative.")

        strike_tensor, tau_tensor, vol_tensor = torch.broadcast_tensors(
            strike_tensor,
            tau_tensor,
            vol_tensor,
        )
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = torch.broadcast_tensors(
            spot,
            strike_tensor,
            tau_tensor,
            vol_tensor,
        )
        return spot_tensor, strike_tensor, tau_tensor, vol_tensor

    def european_call_price(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return self._call_price_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def european_call_delta(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return self._call_delta_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def european_put_price(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return self._put_price_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def european_put_delta(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return self._put_delta_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def european_put_gamma(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return self._gamma_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def european_put_vega(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return self._vega_from_resolved_inputs(
            spot=spot_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
            strike=strike_tensor,
        )

    def european_put_observables(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> BlackScholesPutObservables:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        return BlackScholesPutObservables(
            implied_vol=vol_tensor,
            price=self._put_price_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
            delta=self._put_delta_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
            gamma=self._gamma_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
            vega=self._vega_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
        )

    def down_and_out_put_price(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        barrier: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor = (
            self._resolve_barrier_inputs(
                spot=spot,
                strike=strike,
                barrier=barrier,
                time_to_maturity=time_to_maturity,
                volatility=volatility,
            )
        )
        return self._down_and_out_put_price_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            barrier=barrier_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def down_and_out_put_delta(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        barrier: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor = (
            self._resolve_barrier_inputs(
                spot=spot,
                strike=strike,
                barrier=barrier,
                time_to_maturity=time_to_maturity,
                volatility=volatility,
            )
        )
        return self._down_and_out_put_delta_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            barrier=barrier_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def down_and_out_put_gamma(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        barrier: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor = (
            self._resolve_barrier_inputs(
                spot=spot,
                strike=strike,
                barrier=barrier,
                time_to_maturity=time_to_maturity,
                volatility=volatility,
            )
        )
        return self._down_and_out_put_gamma_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            barrier=barrier_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def down_and_out_put_vega(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        barrier: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor = (
            self._resolve_barrier_inputs(
                spot=spot,
                strike=strike,
                barrier=barrier,
                time_to_maturity=time_to_maturity,
                volatility=volatility,
            )
        )
        return self._down_and_out_put_vega_from_resolved_inputs(
            spot=spot_tensor,
            strike=strike_tensor,
            barrier=barrier_tensor,
            tau=tau_tensor,
            volatility=vol_tensor,
        )

    def down_and_out_put_observables(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        barrier: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> BlackScholesPutObservables:
        spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor = (
            self._resolve_barrier_inputs(
                spot=spot,
                strike=strike,
                barrier=barrier,
                time_to_maturity=time_to_maturity,
                volatility=volatility,
            )
        )
        return BlackScholesPutObservables(
            implied_vol=vol_tensor,
            price=self._down_and_out_put_price_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                barrier=barrier_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
            delta=self._down_and_out_put_delta_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                barrier=barrier_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
            gamma=self._down_and_out_put_gamma_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                barrier=barrier_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
            vega=self._down_and_out_put_vega_from_resolved_inputs(
                spot=spot_tensor,
                strike=strike_tensor,
                barrier=barrier_tensor,
                tau=tau_tensor,
                volatility=vol_tensor,
            ),
        )

    def implied_volatility_from_price(
        self,
        *,
        option_price: Tensor,
        option_type: OptionType,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        initial_volatility: Tensor | float | None = None,
        min_volatility: float = 1e-6,
        max_volatility: float = 1.0,
        max_iterations: int = 80,
        absolute_tolerance: float = 1e-8,
        relative_tolerance: float = 1e-6,
        min_vega: float = 1e-8,
    ) -> Tensor:
        if max_iterations <= 0:
            raise ValueError("max_iterations must be strictly positive.")
        if min_volatility < 0.0 or max_volatility <= min_volatility:
            raise ValueError("Volatility search bounds are invalid.")
        if absolute_tolerance < 0.0 or relative_tolerance < 0.0:
            raise ValueError("Volatility solver tolerances must be non-negative.")
        if min_vega <= 0.0:
            raise ValueError("min_vega must be strictly positive.")

        spot_tensor, strike_tensor, tau_tensor, _ = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=min_volatility,
        )
        price_tensor = _as_tensor(option_price, reference=spot_tensor)
        spot_tensor, strike_tensor, tau_tensor, price_tensor = torch.broadcast_tensors(
            spot_tensor,
            strike_tensor,
            tau_tensor,
            price_tensor,
        )

        implied_vol = torch.zeros_like(price_tensor)
        active = tau_tensor > 0.0
        if not torch.any(active):
            return implied_vol

        active_spot = spot_tensor[active]
        active_strike = strike_tensor[active]
        active_tau = tau_tensor[active]
        active_price = price_tensor[active]
        active_discounted_spot, active_discounted_strike = (
            self._discounted_spot_and_strike(
                spot=active_spot,
                strike=active_strike,
                tau=active_tau,
            )
        )
        active_sqrt_tau = active_tau.sqrt()
        active_log_moneyness = torch.log(active_spot / active_strike)
        carry = (
            self.risk_free_rate.to(device=active_spot.device, dtype=active_spot.dtype)
            - self.dividend_yield.to(
                device=active_spot.device,
                dtype=active_spot.dtype,
            )
        )

        low = torch.full_like(active_price, min_volatility)
        high = torch.full_like(active_price, max_volatility)

        for _ in range(8):
            high_price = self._option_price_from_contract_terms(
                option_type=option_type,
                discounted_spot=active_discounted_spot,
                discounted_strike=active_discounted_strike,
                log_moneyness=active_log_moneyness,
                tau=active_tau,
                sqrt_tau=active_sqrt_tau,
                carry=carry,
                volatility=high,
            )
            needs_more_room = high_price < active_price
            if not torch.any(needs_more_room):
                break
            high = torch.where(needs_more_room, 2.0 * high, high)

        if initial_volatility is None:
            vol = 0.5 * (low + high)
        else:
            initial_tensor = _as_tensor(initial_volatility, reference=active_price)
            initial_tensor = torch.broadcast_tensors(
                initial_tensor,
                active_price,
            )[0]
            vol = initial_tensor.clamp(min=low, max=high)

        price_estimate = self._option_price_from_contract_terms(
            option_type=option_type,
            discounted_spot=active_discounted_spot,
            discounted_strike=active_discounted_strike,
            log_moneyness=active_log_moneyness,
            tau=active_tau,
            sqrt_tau=active_sqrt_tau,
            carry=carry,
            volatility=vol,
        )
        tolerance = absolute_tolerance + relative_tolerance * active_price.abs()

        for _ in range(max_iterations):
            error = price_estimate - active_price
            low = torch.where(error < 0.0, vol, low)
            high = torch.where(error >= 0.0, vol, high)

            converged = error.abs() <= tolerance
            if torch.all(converged):
                break

            vega = self._vega_from_contract_terms(
                discounted_spot=active_discounted_spot,
                log_moneyness=active_log_moneyness,
                tau=active_tau,
                sqrt_tau=active_sqrt_tau,
                carry=carry,
                volatility=vol,
            )
            bisect = 0.5 * (low + high)
            newton = vol - error / vega.clamp_min(min_vega)
            use_newton = (
                (vega >= min_vega)
                & torch.isfinite(newton)
                & (newton > low)
                & (newton < high)
            )
            candidate = torch.where(use_newton, newton, bisect)
            candidate = torch.where(converged, vol, candidate)

            price_estimate = self._option_price_from_contract_terms(
                option_type=option_type,
                discounted_spot=active_discounted_spot,
                discounted_strike=active_discounted_strike,
                log_moneyness=active_log_moneyness,
                tau=active_tau,
                sqrt_tau=active_sqrt_tau,
                carry=carry,
                volatility=candidate,
            )
            vol = candidate

        implied_vol[active] = torch.where(
            torch.isfinite(vol),
            vol,
            0.5 * (low + high),
        )
        return implied_vol

    def _resolve_barrier_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        barrier: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        spot_tensor, strike_tensor, tau_tensor, vol_tensor = self._resolve_inputs(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            volatility=volatility,
        )
        barrier_tensor = _as_tensor(barrier, reference=spot_tensor)
        if torch.any(barrier_tensor <= 0.0):
            raise ValueError("barrier must be strictly positive.")
        spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor = (
            torch.broadcast_tensors(
                spot_tensor,
                strike_tensor,
                barrier_tensor,
                tau_tensor,
                vol_tensor,
            )
        )
        if torch.any(barrier_tensor >= strike_tensor):
            raise ValueError(
                "down-and-out put formulas currently require barrier < strike."
            )
        return spot_tensor, strike_tensor, barrier_tensor, tau_tensor, vol_tensor

    def _discounted_spot_and_strike(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
    ) -> tuple[Tensor, Tensor]:
        risk_free_rate = self.risk_free_rate.to(device=spot.device, dtype=spot.dtype)
        dividend_yield = self.dividend_yield.to(device=spot.device, dtype=spot.dtype)
        discounted_spot = spot * torch.exp(-dividend_yield * tau)
        discounted_strike = strike * torch.exp(-risk_free_rate * tau)
        return discounted_spot, discounted_strike

    def _call_price_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        intrinsic = torch.relu(spot - strike)
        result = intrinsic.clone()
        active = tau > 0.0
        if not torch.any(active):
            return result

        discounted_spot, discounted_strike = self._discounted_spot_and_strike(
            spot=spot,
            strike=strike,
            tau=tau,
        )
        continuous_active = active & (volatility > 0.0)
        if torch.any(continuous_active):
            d1, d2 = self._d1_d2(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            result[continuous_active] = (
                discounted_spot[continuous_active] * _standard_normal_cdf(d1)
                - discounted_strike[continuous_active] * _standard_normal_cdf(d2)
            )

        deterministic_active = active & (volatility <= 0.0)
        if torch.any(deterministic_active):
            result[deterministic_active] = torch.relu(
                discounted_spot[deterministic_active]
                - discounted_strike[deterministic_active]
            )
        return result

    def _put_price_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        intrinsic = torch.relu(strike - spot)
        active = tau > 0.0
        if not torch.any(active):
            return intrinsic

        continuous_active = active & (volatility > 0.0)
        deterministic_active = active & ~continuous_active
        discounted_spot, discounted_strike = self._discounted_spot_and_strike(
            spot=spot,
            strike=strike,
            tau=tau,
        )

        result = intrinsic.clone()
        if torch.any(continuous_active):
            d1, d2 = self._d1_d2(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            result[continuous_active] = (
                discounted_strike[continuous_active] * _standard_normal_cdf(-d2)
                - discounted_spot[continuous_active] * _standard_normal_cdf(-d1)
            )

        if torch.any(deterministic_active):
            result[deterministic_active] = torch.relu(
                discounted_strike[deterministic_active]
                - discounted_spot[deterministic_active]
            )
        return result

    def _call_delta_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        expired = tau <= 0.0
        result = torch.zeros_like(spot)
        result = torch.where(expired, (spot > strike).to(spot.dtype), result)
        dividend_yield = self.dividend_yield.to(device=spot.device, dtype=spot.dtype)

        continuous_active = (tau > 0.0) & (volatility > 0.0)
        if torch.any(continuous_active):
            d1, _ = self._d1_d2(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            result[continuous_active] = torch.exp(
                -dividend_yield * tau[continuous_active]
            ) * _standard_normal_cdf(d1)

        deterministic_active = (tau > 0.0) & (volatility <= 0.0)
        if torch.any(deterministic_active):
            discounted_spot, discounted_strike = self._discounted_spot_and_strike(
                spot=spot[deterministic_active],
                strike=strike[deterministic_active],
                tau=tau[deterministic_active],
            )
            result[deterministic_active] = (
                discounted_spot > discounted_strike
            ).to(spot.dtype)
        return result

    def _put_delta_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        expired = tau <= 0.0
        result = torch.zeros_like(spot)
        result = torch.where(expired, -(spot < strike).to(spot.dtype), result)
        dividend_yield = self.dividend_yield.to(device=spot.device, dtype=spot.dtype)

        continuous_active = (tau > 0.0) & (volatility > 0.0)
        if torch.any(continuous_active):
            d1, _ = self._d1_d2(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            result[continuous_active] = -torch.exp(
                -dividend_yield * tau[continuous_active]
            ) * _standard_normal_cdf(-d1)

        deterministic_active = (tau > 0.0) & (volatility <= 0.0)
        if torch.any(deterministic_active):
            discounted_spot, discounted_strike = self._discounted_spot_and_strike(
                spot=spot[deterministic_active],
                strike=strike[deterministic_active],
                tau=tau[deterministic_active],
            )
            result[deterministic_active] = -(
                discounted_spot < discounted_strike
            ).to(spot.dtype)
        return result

    def _gamma_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        result = torch.zeros_like(spot)
        dividend_yield = self.dividend_yield.to(device=spot.device, dtype=spot.dtype)
        continuous_active = (tau > 0.0) & (volatility > 0.0)
        if torch.any(continuous_active):
            d1, _ = self._d1_d2(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            sqrt_tau = tau[continuous_active].sqrt()
            sigma_sqrt_tau = volatility[continuous_active] * sqrt_tau
            result[continuous_active] = torch.exp(
                -dividend_yield * tau[continuous_active]
            ) * _standard_normal_pdf(d1) / (spot[continuous_active] * sigma_sqrt_tau)
        return result

    def _vega_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        result = torch.zeros_like(spot)
        dividend_yield = self.dividend_yield.to(device=spot.device, dtype=spot.dtype)
        continuous_active = (tau > 0.0) & (volatility > 0.0)
        if torch.any(continuous_active):
            d1, _ = self._d1_d2(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            sqrt_tau = tau[continuous_active].sqrt()
            result[continuous_active] = (
                spot[continuous_active]
                * torch.exp(-dividend_yield * tau[continuous_active])
                * _standard_normal_pdf(d1)
                * sqrt_tau
            )
        return result

    def _down_and_out_put_price_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        result = torch.zeros_like(spot)
        alive = spot > barrier
        expired_alive = (tau <= 0.0) & alive
        if torch.any(expired_alive):
            result[expired_alive] = torch.relu(
                strike[expired_alive] - spot[expired_alive]
            )

        continuous_active = (tau > 0.0) & alive & (volatility > 0.0)
        if torch.any(continuous_active):
            vanilla_price = self._put_price_from_resolved_inputs(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            knocked_in_low = self._down_and_out_put_low_region_terms(
                spot=spot[continuous_active],
                strike=strike[continuous_active],
                barrier=barrier[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            reflected_spot = barrier[continuous_active].square() / spot[continuous_active]
            reflected_price = self._put_price_from_resolved_inputs(
                spot=reflected_spot,
                strike=strike[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            reflected_low = self._down_and_out_put_low_region_terms(
                spot=reflected_spot,
                strike=strike[continuous_active],
                barrier=barrier[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            scale = self._down_and_out_put_reflection_scale(
                spot=spot[continuous_active],
                barrier=barrier[continuous_active],
                volatility=volatility[continuous_active],
            )
            result[continuous_active] = (
                vanilla_price - knocked_in_low - scale * (reflected_price - reflected_low)
            ).clamp_min(0.0)

        deterministic_active = (tau > 0.0) & alive & (volatility <= 0.0)
        if torch.any(deterministic_active):
            result[deterministic_active] = self._down_and_out_put_deterministic_price(
                spot=spot[deterministic_active],
                strike=strike[deterministic_active],
                barrier=barrier[deterministic_active],
                tau=tau[deterministic_active],
            )
        return result

    def _down_and_out_put_delta_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        result = torch.zeros_like(spot)
        alive = spot > barrier
        expired_alive = (tau <= 0.0) & alive
        if torch.any(expired_alive):
            result[expired_alive] = -(
                spot[expired_alive] < strike[expired_alive]
            ).to(spot.dtype)

        continuous_active = (tau > 0.0) & alive & (volatility > 0.0)
        if torch.any(continuous_active):
            active_spot = spot[continuous_active]
            active_eps = (1e-3 * active_spot.abs()).clamp_min(1e-3)
            price_up = self._down_and_out_put_price_from_resolved_inputs(
                spot=active_spot + active_eps,
                strike=strike[continuous_active],
                barrier=barrier[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            price_down = self._down_and_out_put_price_from_resolved_inputs(
                spot=(active_spot - active_eps).clamp_min(
                    barrier[continuous_active] + 0.5 * active_eps
                ),
                strike=strike[continuous_active],
                barrier=barrier[continuous_active],
                tau=tau[continuous_active],
                volatility=volatility[continuous_active],
            )
            denominator = (
                (active_spot + active_eps)
                - (active_spot - active_eps).clamp_min(
                    barrier[continuous_active] + 0.5 * active_eps
                )
            )
            result[continuous_active] = (price_up - price_down) / denominator

        deterministic_active = (tau > 0.0) & alive & (volatility <= 0.0)
        if torch.any(deterministic_active):
            result[deterministic_active] = self._down_and_out_put_deterministic_delta(
                spot=spot[deterministic_active],
                strike=strike[deterministic_active],
                barrier=barrier[deterministic_active],
                tau=tau[deterministic_active],
            )
        return result

    def _down_and_out_put_gamma_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        result = torch.zeros_like(spot)
        continuous_active = (tau > 0.0) & (spot > barrier) & (volatility > 0.0)
        if not torch.any(continuous_active):
            return result

        active_spot = spot[continuous_active]
        active_eps = (2e-3 * active_spot.abs()).clamp_min(2e-3)
        price_up = self._down_and_out_put_price_from_resolved_inputs(
            spot=active_spot + active_eps,
            strike=strike[continuous_active],
            barrier=barrier[continuous_active],
            tau=tau[continuous_active],
            volatility=volatility[continuous_active],
        )
        price_mid = self._down_and_out_put_price_from_resolved_inputs(
            spot=active_spot,
            strike=strike[continuous_active],
            barrier=barrier[continuous_active],
            tau=tau[continuous_active],
            volatility=volatility[continuous_active],
        )
        price_down = self._down_and_out_put_price_from_resolved_inputs(
            spot=(active_spot - active_eps).clamp_min(
                barrier[continuous_active] + 0.5 * active_eps
            ),
            strike=strike[continuous_active],
            barrier=barrier[continuous_active],
            tau=tau[continuous_active],
            volatility=volatility[continuous_active],
        )
        result[continuous_active] = (
            price_up - 2.0 * price_mid + price_down
        ) / active_eps.square()
        return result

    def _down_and_out_put_vega_from_resolved_inputs(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        result = torch.zeros_like(spot)
        continuous_active = (tau > 0.0) & (spot > barrier) & (volatility > 0.0)
        if not torch.any(continuous_active):
            return result

        active_vol = volatility[continuous_active]
        vol_eps = (1e-4 * active_vol.abs()).clamp_min(1e-4)
        price_up = self._down_and_out_put_price_from_resolved_inputs(
            spot=spot[continuous_active],
            strike=strike[continuous_active],
            barrier=barrier[continuous_active],
            tau=tau[continuous_active],
            volatility=active_vol + vol_eps,
        )
        price_down = self._down_and_out_put_price_from_resolved_inputs(
            spot=spot[continuous_active],
            strike=strike[continuous_active],
            barrier=barrier[continuous_active],
            tau=tau[continuous_active],
            volatility=(active_vol - vol_eps).clamp_min(1e-6),
        )
        denominator = (active_vol + vol_eps) - (active_vol - vol_eps).clamp_min(1e-6)
        result[continuous_active] = (price_up - price_down) / denominator
        return result

    def _down_and_out_put_reflection_scale(
        self,
        *,
        spot: Tensor,
        barrier: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        carry = self.risk_free_rate.to(device=spot.device, dtype=spot.dtype) - self.dividend_yield.to(
            device=spot.device,
            dtype=spot.dtype,
        )
        pow_exponent = 1.0 - 2.0 * carry / volatility.square()
        return torch.exp(pow_exponent * torch.log(barrier / spot))

    def _down_and_out_put_low_region_terms(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        discounted_spot, discounted_strike = self._discounted_spot_and_strike(
            spot=spot,
            strike=strike,
            tau=tau,
        )
        d1, d2 = self._d1_d2(
            spot=spot,
            strike=barrier,
            tau=tau,
            volatility=volatility,
        )
        return (
            discounted_strike * _standard_normal_cdf(-d2)
            - discounted_spot * _standard_normal_cdf(-d1)
        )

    def _down_and_out_put_deterministic_price(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
    ) -> Tensor:
        carry = self.risk_free_rate.to(device=spot.device, dtype=spot.dtype) - self.dividend_yield.to(
            device=spot.device,
            dtype=spot.dtype,
        )
        forward_spot = spot * torch.exp(carry * tau)
        survives = (carry >= 0.0) | (forward_spot > barrier)
        discounted_payoff = torch.exp(
            -self.risk_free_rate.to(device=spot.device, dtype=spot.dtype) * tau
        ) * torch.relu(strike - forward_spot)
        return torch.where(survives, discounted_payoff, torch.zeros_like(discounted_payoff))

    def _down_and_out_put_deterministic_delta(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        barrier: Tensor,
        tau: Tensor,
    ) -> Tensor:
        carry = self.risk_free_rate.to(device=spot.device, dtype=spot.dtype) - self.dividend_yield.to(
            device=spot.device,
            dtype=spot.dtype,
        )
        forward_spot = spot * torch.exp(carry * tau)
        survives = (carry >= 0.0) | (forward_spot > barrier)
        delta = -torch.exp(
            -self.dividend_yield.to(device=spot.device, dtype=spot.dtype) * tau
        ) * (forward_spot < strike).to(spot.dtype)
        return torch.where(survives, delta, torch.zeros_like(delta))

    def _option_price_from_contract_terms(
        self,
        *,
        option_type: OptionType,
        discounted_spot: Tensor,
        discounted_strike: Tensor,
        log_moneyness: Tensor,
        tau: Tensor,
        sqrt_tau: Tensor,
        carry: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        d1, d2 = self._d1_d2_from_contract_terms(
            log_moneyness=log_moneyness,
            tau=tau,
            sqrt_tau=sqrt_tau,
            carry=carry,
            volatility=volatility,
        )
        if option_type == "call":
            return (
                discounted_spot * _standard_normal_cdf(d1)
                - discounted_strike * _standard_normal_cdf(d2)
            )
        return (
            discounted_strike * _standard_normal_cdf(-d2)
            - discounted_spot * _standard_normal_cdf(-d1)
        )

    def _vega_from_contract_terms(
        self,
        *,
        discounted_spot: Tensor,
        log_moneyness: Tensor,
        tau: Tensor,
        sqrt_tau: Tensor,
        carry: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        d1, _ = self._d1_d2_from_contract_terms(
            log_moneyness=log_moneyness,
            tau=tau,
            sqrt_tau=sqrt_tau,
            carry=carry,
            volatility=volatility,
        )
        return discounted_spot * _standard_normal_pdf(d1) * sqrt_tau

    def _option_price_from_resolved_inputs(
        self,
        *,
        option_type: OptionType,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> Tensor:
        if option_type == "call":
            return self._call_price_from_resolved_inputs(
                spot=spot,
                strike=strike,
                tau=tau,
                volatility=volatility,
            )
        return self._put_price_from_resolved_inputs(
            spot=spot,
            strike=strike,
            tau=tau,
            volatility=volatility,
        )

    def _d1_d2_from_contract_terms(
        self,
        *,
        log_moneyness: Tensor,
        tau: Tensor,
        sqrt_tau: Tensor,
        carry: Tensor,
        volatility: Tensor,
    ) -> tuple[Tensor, Tensor]:
        sigma_sqrt_tau = volatility * sqrt_tau
        d1 = (
            log_moneyness
            + (carry + 0.5 * volatility.square()) * tau
        ) / sigma_sqrt_tau
        d2 = d1 - sigma_sqrt_tau
        return d1, d2

    def _d1_d2(
        self,
        *,
        spot: Tensor,
        strike: Tensor,
        tau: Tensor,
        volatility: Tensor,
    ) -> tuple[Tensor, Tensor]:
        sqrt_tau = tau.sqrt()
        sigma_sqrt_tau = volatility * sqrt_tau
        carry = self.risk_free_rate.to(device=spot.device, dtype=spot.dtype) - self.dividend_yield.to(
            device=spot.device,
            dtype=spot.dtype,
        )
        d1 = (
            torch.log(spot / strike)
            + (carry + 0.5 * volatility.square()) * tau
        ) / sigma_sqrt_tau
        d2 = d1 - sigma_sqrt_tau
        return d1, d2
