from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from reshedge.pricing.black_scholes import BlackScholesPricer
from reshedge.pricing.base import InnerPricer


@dataclass(frozen=True, slots=True)
class HestonPricingParameters:
    kappa: float
    theta: float
    vol_of_vol: float
    rho: float

    def __post_init__(self) -> None:
        if self.kappa <= 0.0:
            raise ValueError("kappa must be strictly positive.")
        if self.theta < 0.0:
            raise ValueError("theta must be non-negative.")
        if self.vol_of_vol <= 0.0:
            raise ValueError("vol_of_vol must be strictly positive.")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1].")


class HestonPricer(InnerPricer):
    """Vectorized semi-closed-form Heston pricer using fixed Gauss-Legendre quadrature."""

    def __init__(
        self,
        parameters: HestonPricingParameters,
        *,
        integration_order: int = 64,
        integration_upper_bound: float = 100.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if integration_order <= 0:
            raise ValueError("integration_order must be strictly positive.")
        if integration_upper_bound <= 0.0:
            raise ValueError("integration_upper_bound must be strictly positive.")

        self.register_buffer("kappa", torch.tensor(parameters.kappa, dtype=dtype))
        self.register_buffer("theta", torch.tensor(parameters.theta, dtype=dtype))
        self.register_buffer(
            "vol_of_vol",
            torch.tensor(parameters.vol_of_vol, dtype=dtype),
        )
        self.register_buffer("rho", torch.tensor(parameters.rho, dtype=dtype))

        nodes, weights = np.polynomial.legendre.leggauss(integration_order)
        self.register_buffer("quadrature_nodes", torch.tensor(nodes, dtype=dtype))
        self.register_buffer("quadrature_weights", torch.tensor(weights, dtype=dtype))
        self.integration_upper_bound = integration_upper_bound
        self._bs_proxy = BlackScholesPricer(
            volatility=max(math.sqrt(parameters.theta), 1e-6),
            dtype=dtype,
        )

    def european_call_price(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
    ) -> Tensor:
        spot_tensor, variance_tensor, strike_tensor, tau_tensor = self._resolve_inputs(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=time_to_maturity,
        )
        if float(self.vol_of_vol.item()) <= 1e-3:
            return self._deterministic_variance_call_price(
                spot=spot_tensor,
                variance=variance_tensor,
                strike=strike_tensor,
                tau=tau_tensor,
            )
        intrinsic = torch.relu(spot_tensor - strike_tensor)
        active = tau_tensor > 0.0
        if not torch.any(active):
            return intrinsic

        u, weights = self._quadrature_tensors(spot_tensor)
        spot_e = spot_tensor.unsqueeze(-1)
        variance_e = variance_tensor.unsqueeze(-1)
        strike_e = strike_tensor.unsqueeze(-1)
        tau_e = tau_tensor.unsqueeze(-1)
        log_strike = torch.log(strike_e)

        cf_u = self._characteristic_function(
            u=u,
            spot=spot_e,
            variance=variance_e,
            tau=tau_e,
        )
        cf_u_minus_i = self._characteristic_function(
            u=u - 1j,
            spot=spot_e,
            variance=variance_e,
            tau=tau_e,
        )
        exp_term = torch.exp(-1j * u * log_strike)
        i_u = 1j * u

        integrand_p1 = torch.real(exp_term * cf_u_minus_i / (i_u * spot_e))
        integrand_p2 = torch.real(exp_term * cf_u / i_u)
        p1 = 0.5 + (weights * integrand_p1).sum(dim=-1) / math.pi
        p2 = 0.5 + (weights * integrand_p2).sum(dim=-1) / math.pi

        call = spot_tensor * p1 - strike_tensor * p2
        call = torch.where(active, call, intrinsic)
        return call.clamp_min(intrinsic).clamp_max(spot_tensor)

    def european_put_price(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
    ) -> Tensor:
        spot_tensor, variance_tensor, strike_tensor, tau_tensor = self._resolve_inputs(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=time_to_maturity,
        )
        call = self.european_call_price(
            spot=spot_tensor,
            variance=variance_tensor,
            strike=strike_tensor,
            time_to_maturity=tau_tensor,
        )
        put = call - spot_tensor + strike_tensor
        return put.clamp_min(torch.relu(strike_tensor - spot_tensor)).clamp_max(strike_tensor)

    def european_call_price_for_strikes(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor,
        time_to_maturity: Tensor,
    ) -> Tensor:
        spot_tensor, variance_tensor, tau_tensor = self._resolve_state_inputs(
            spot=spot,
            variance=variance,
            time_to_maturity=time_to_maturity,
        )
        strike_tensor = strike.to(device=spot_tensor.device, dtype=spot_tensor.dtype)
        if torch.any(strike_tensor <= 0.0):
            raise ValueError("strike must be strictly positive.")

        extra_dims = max(strike_tensor.ndim - spot_tensor.ndim, 0)
        spot_expanded, variance_expanded, strike_expanded, tau_expanded = torch.broadcast_tensors(
            self._expand_state_for_strike_dims(spot_tensor, extra_dims),
            self._expand_state_for_strike_dims(variance_tensor, extra_dims),
            strike_tensor,
            self._expand_state_for_strike_dims(tau_tensor, extra_dims),
        )

        if float(self.vol_of_vol.item()) <= 1e-3:
            return self._deterministic_variance_call_price(
                spot=spot_expanded,
                variance=variance_expanded,
                strike=strike_expanded,
                tau=tau_expanded,
            )

        intrinsic = torch.relu(spot_expanded - strike_expanded)
        active = tau_expanded > 0.0
        if not torch.any(active):
            return intrinsic

        u, weights = self._quadrature_tensors(spot_tensor)
        strike_e = strike_expanded.unsqueeze(-1)
        log_strike = torch.log(strike_e)

        cf_u = self._characteristic_function(
            u=u,
            spot=spot_tensor.unsqueeze(-1),
            variance=variance_tensor.unsqueeze(-1),
            tau=tau_tensor.unsqueeze(-1),
        )
        cf_u_minus_i = self._characteristic_function(
            u=u - 1j,
            spot=spot_tensor.unsqueeze(-1),
            variance=variance_tensor.unsqueeze(-1),
            tau=tau_tensor.unsqueeze(-1),
        )
        u_expanded = self._expand_quadrature_for_strike_dims(u, extra_dims)
        weights_expanded = self._expand_quadrature_for_strike_dims(weights, extra_dims)
        cf_u_expanded = self._expand_quadrature_for_strike_dims(cf_u, extra_dims)
        cf_u_minus_i_expanded = self._expand_quadrature_for_strike_dims(cf_u_minus_i, extra_dims)
        spot_e = spot_expanded.unsqueeze(-1)
        i_u = 1j * u_expanded
        exp_term = torch.exp(-1j * u_expanded * log_strike)

        integrand_p1 = torch.real(exp_term * cf_u_minus_i_expanded / (i_u * spot_e))
        integrand_p2 = torch.real(exp_term * cf_u_expanded / i_u)
        p1 = 0.5 + (weights_expanded * integrand_p1).sum(dim=-1) / math.pi
        p2 = 0.5 + (weights_expanded * integrand_p2).sum(dim=-1) / math.pi

        call = spot_expanded * p1 - strike_expanded * p2
        call = torch.where(active, call, intrinsic)
        return call.clamp_min(intrinsic).clamp_max(spot_expanded)

    def european_put_price_for_strikes(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor,
        time_to_maturity: Tensor,
    ) -> Tensor:
        spot_tensor, _, _ = self._resolve_state_inputs(
            spot=spot,
            variance=variance,
            time_to_maturity=time_to_maturity,
        )
        call = self.european_call_price_for_strikes(
            spot=spot,
            variance=variance,
            strike=strike,
            time_to_maturity=time_to_maturity,
        )
        extra_dims = max(call.ndim - spot_tensor.ndim, 0)
        spot_expanded = self._expand_state_for_strike_dims(
            spot_tensor.to(device=call.device, dtype=call.dtype),
            extra_dims,
        )
        strike_expanded = strike.to(device=call.device, dtype=call.dtype)
        put = call - spot_expanded + strike_expanded
        return put.clamp_min(torch.relu(strike_expanded - spot_expanded)).clamp_max(strike_expanded)

    def european_put_delta(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        raise NotImplementedError("Use BlackScholesPricer for benchmark deltas.")

    def european_put_gamma(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        raise NotImplementedError("Use BlackScholesPricer for benchmark gammas.")

    def european_put_vega(
        self,
        *,
        spot: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
        volatility: Tensor | float | None = None,
    ) -> Tensor:
        raise NotImplementedError("Use BlackScholesPricer for benchmark vegas.")

    def _resolve_inputs(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor | float,
        time_to_maturity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if torch.any(spot <= 0.0):
            raise ValueError("spot must be strictly positive.")
        if torch.any(variance < 0.0):
            raise ValueError("variance must be non-negative.")
        if torch.any(time_to_maturity < 0.0):
            raise ValueError("time_to_maturity must be non-negative.")

        strike_tensor = (
            strike.to(device=spot.device, dtype=spot.dtype)
            if isinstance(strike, Tensor)
            else torch.as_tensor(strike, device=spot.device, dtype=spot.dtype)
        )
        if torch.any(strike_tensor <= 0.0):
            raise ValueError("strike must be strictly positive.")

        tau_tensor = time_to_maturity.to(device=spot.device, dtype=spot.dtype)
        variance_tensor = variance.to(device=spot.device, dtype=spot.dtype)
        spot_tensor, variance_tensor, strike_tensor, tau_tensor = torch.broadcast_tensors(
            spot,
            variance_tensor,
            strike_tensor,
            tau_tensor,
        )
        return spot_tensor, variance_tensor, strike_tensor, tau_tensor

    def _resolve_state_inputs(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        time_to_maturity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if torch.any(spot <= 0.0):
            raise ValueError("spot must be strictly positive.")
        if torch.any(variance < 0.0):
            raise ValueError("variance must be non-negative.")
        if torch.any(time_to_maturity < 0.0):
            raise ValueError("time_to_maturity must be non-negative.")

        tau_tensor = time_to_maturity.to(device=spot.device, dtype=spot.dtype)
        variance_tensor = variance.to(device=spot.device, dtype=spot.dtype)
        return torch.broadcast_tensors(spot, variance_tensor, tau_tensor)

    def _quadrature_tensors(self, reference: Tensor) -> tuple[Tensor, Tensor]:
        half_width = 0.5 * self.integration_upper_bound
        nodes = self.quadrature_nodes.to(device=reference.device, dtype=reference.dtype)
        weights = self.quadrature_weights.to(
            device=reference.device,
            dtype=reference.dtype,
        )
        u = half_width * (nodes + 1.0)
        mapped_weights = half_width * weights
        shape = (1,) * reference.ndim + (u.numel(),)
        return u.reshape(shape), mapped_weights.reshape(shape)

    def _expand_state_for_strike_dims(self, tensor: Tensor, extra_dims: int) -> Tensor:
        if extra_dims <= 0:
            return tensor
        return tensor.reshape(tensor.shape + (1,) * extra_dims)

    def _expand_quadrature_for_strike_dims(self, tensor: Tensor, extra_dims: int) -> Tensor:
        if extra_dims <= 0:
            return tensor
        return tensor.reshape(tensor.shape[:-1] + (1,) * extra_dims + (tensor.shape[-1],))

    def _characteristic_function(
        self,
        *,
        u: Tensor,
        spot: Tensor,
        variance: Tensor,
        tau: Tensor,
    ) -> Tensor:
        complex_dtype = torch.complex64 if spot.dtype == torch.float32 else torch.complex128
        u_complex = u.to(device=spot.device, dtype=complex_dtype)
        spot_complex = spot.to(dtype=complex_dtype)
        variance_complex = variance.to(dtype=complex_dtype)
        tau_complex = tau.to(dtype=complex_dtype)

        i = torch.tensor(1j, device=spot.device, dtype=complex_dtype)
        kappa = self.kappa.to(device=spot.device, dtype=complex_dtype)
        theta = self.theta.to(device=spot.device, dtype=complex_dtype)
        sigma = self.vol_of_vol.to(device=spot.device, dtype=complex_dtype)
        rho = self.rho.to(device=spot.device, dtype=complex_dtype)

        b = kappa - rho * sigma * i * u_complex
        d = torch.sqrt(b.square() + sigma.square() * (u_complex.square() + i * u_complex))
        d = torch.where(torch.real(d) < 0.0, -d, d)
        g = (b - d) / (b + d)
        exp_neg_dt = torch.exp(-d * tau_complex)

        one = torch.ones((), device=spot.device, dtype=complex_dtype)
        denominator = one - g * exp_neg_dt
        c = (kappa * theta / sigma.square()) * (
            (b - d) * tau_complex - 2.0 * torch.log((one - g * exp_neg_dt) / (one - g))
        )
        d_term = ((b - d) / sigma.square()) * ((one - exp_neg_dt) / denominator)
        return torch.exp(c + d_term * variance_complex + i * u_complex * torch.log(spot_complex))

    def _deterministic_variance_call_price(
        self,
        *,
        spot: Tensor,
        variance: Tensor,
        strike: Tensor,
        tau: Tensor,
    ) -> Tensor:
        effective_vol = torch.zeros_like(spot)
        active = tau > 0.0
        if torch.any(active):
            kappa = self.kappa.to(device=spot.device, dtype=spot.dtype)
            theta = self.theta.to(device=spot.device, dtype=spot.dtype)
            integrated_variance = theta * tau[active] + (
                variance[active] - theta
            ) * (1.0 - torch.exp(-kappa * tau[active])) / kappa
            effective_vol[active] = torch.sqrt(
                (integrated_variance / tau[active]).clamp_min(0.0)
            )
        return self._bs_proxy.european_call_price(
            spot=spot,
            strike=strike,
            time_to_maturity=tau,
            volatility=effective_vol,
        )
