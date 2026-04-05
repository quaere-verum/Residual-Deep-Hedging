from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class SurfaceGridDefinition:
    """Relative-tenor smile bucket definition for a quoted option surface."""

    tenors: Tensor
    signed_delta_buckets: Tensor

    def __post_init__(self) -> None:
        if self.tenors.ndim != 1:
            raise ValueError("tenors must be one-dimensional.")
        if self.signed_delta_buckets.ndim != 1:
            raise ValueError("signed_delta_buckets must be one-dimensional.")
        if self.tenors.numel() == 0:
            raise ValueError("tenors must contain at least one tenor.")
        if self.signed_delta_buckets.numel() == 0:
            raise ValueError(
                "signed_delta_buckets must contain at least one smile bucket."
            )
        if not torch.all(self.tenors > 0.0):
            raise ValueError("tenors must be strictly positive.")
        if not torch.all(self.tenors[1:] > self.tenors[:-1]):
            raise ValueError("tenors must be strictly increasing.")
        if torch.any(self.signed_delta_buckets.abs() > 1.0):
            raise ValueError("signed_delta_buckets must lie in [-1, 1].")

    def num_tenors(self) -> int:
        return int(self.tenors.numel())

    def num_buckets(self) -> int:
        return int(self.signed_delta_buckets.numel())


@dataclass(frozen=True, slots=True)
class QuotedSurfaceSnapshot:
    """One-time-slice option surface quotes for a batch of states."""

    definition: SurfaceGridDefinition
    strikes: Tensor
    implied_vols: Tensor
    total_variance: Tensor
    option_prices: Tensor | None = None
    sorted_log_moneyness: Tensor | None = None
    sorted_total_variance: Tensor | None = None

    def __post_init__(self) -> None:
        _validate_surface_tensor_shapes(
            definition=self.definition,
            strikes=self.strikes,
            implied_vols=self.implied_vols,
            total_variance=self.total_variance,
            expect_ndim=3,
        )
        _validate_optional_surface_tensor_shape(
            name="option_prices",
            value=self.option_prices,
            reference=self.strikes,
        )
        _validate_sorted_surface_cache(
            sorted_log_moneyness=self.sorted_log_moneyness,
            sorted_total_variance=self.sorted_total_variance,
            reference=self.strikes,
        )


class BaseQuotedSurfacePath:
    """Common interface for eager and lazy pathwise quoted surfaces."""

    def num_times(self) -> int:
        raise NotImplementedError

    def at_time(self, index: int) -> QuotedSurfaceSnapshot:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class QuotedSurfacePath(BaseQuotedSurfacePath):
    """Pathwise option surface quotes aligned to a simulation grid."""

    definition: SurfaceGridDefinition
    strikes: Tensor
    implied_vols: Tensor
    total_variance: Tensor
    option_prices: Tensor | None = None
    sorted_log_moneyness: Tensor | None = None
    sorted_total_variance: Tensor | None = None

    def __post_init__(self) -> None:
        _validate_surface_tensor_shapes(
            definition=self.definition,
            strikes=self.strikes,
            implied_vols=self.implied_vols,
            total_variance=self.total_variance,
            expect_ndim=4,
        )
        _validate_optional_surface_tensor_shape(
            name="option_prices",
            value=self.option_prices,
            reference=self.strikes,
        )
        _validate_sorted_surface_cache(
            sorted_log_moneyness=self.sorted_log_moneyness,
            sorted_total_variance=self.sorted_total_variance,
            reference=self.strikes,
        )

    def num_times(self) -> int:
        return int(self.strikes.shape[1])

    def at_time(self, index: int) -> QuotedSurfaceSnapshot:
        return QuotedSurfaceSnapshot(
            definition=self.definition,
            strikes=self.strikes[:, index],
            implied_vols=self.implied_vols[:, index],
            total_variance=self.total_variance[:, index],
            option_prices=(
                None if self.option_prices is None else self.option_prices[:, index]
            ),
            sorted_log_moneyness=(
                None
                if self.sorted_log_moneyness is None
                else self.sorted_log_moneyness[:, index]
            ),
            sorted_total_variance=(
                None
                if self.sorted_total_variance is None
                else self.sorted_total_variance[:, index]
            ),
        )


@dataclass(slots=True)
class LazyQuotedSurfacePath(BaseQuotedSurfacePath):
    """Materialize surface slices on demand and memoize them by time index."""

    num_path_times: int
    snapshot_loader: Callable[[int], QuotedSurfaceSnapshot]
    definition: SurfaceGridDefinition | None = None
    _snapshot_cache: dict[int, QuotedSurfaceSnapshot] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _materialized_path: QuotedSurfacePath | None = field(
        default=None,
        init=False,
        repr=False,
    )

    def num_times(self) -> int:
        return self.num_path_times

    def at_time(self, index: int) -> QuotedSurfaceSnapshot:
        if index < 0 or index >= self.num_path_times:
            raise IndexError(f"time index {index} is out of bounds for {self.num_path_times} slices.")
        snapshot = self._snapshot_cache.get(index)
        if snapshot is None:
            snapshot = self.snapshot_loader(index)
            if self.definition is None:
                self.definition = snapshot.definition
            self._snapshot_cache[index] = snapshot
        return snapshot

    @property
    def strikes(self) -> Tensor:
        return self._materialize().strikes

    @property
    def option_prices(self) -> Tensor | None:
        return self._materialize().option_prices

    @property
    def implied_vols(self) -> Tensor:
        return self._materialize().implied_vols

    @property
    def total_variance(self) -> Tensor:
        return self._materialize().total_variance

    @property
    def sorted_log_moneyness(self) -> Tensor | None:
        return self._materialize().sorted_log_moneyness

    @property
    def sorted_total_variance(self) -> Tensor | None:
        return self._materialize().sorted_total_variance

    def _materialize(self) -> QuotedSurfacePath:
        if self._materialized_path is not None:
            return self._materialized_path

        snapshots = [self.at_time(index) for index in range(self.num_path_times)]
        definition = self.definition
        if definition is None:
            raise RuntimeError("lazy surface path definition was not initialized.")
        option_prices = (
            None
            if any(snapshot.option_prices is None for snapshot in snapshots)
            else torch.stack([snapshot.option_prices for snapshot in snapshots], dim=1)
        )
        sorted_log_moneyness = (
            None
            if any(snapshot.sorted_log_moneyness is None for snapshot in snapshots)
            else torch.stack(
                [snapshot.sorted_log_moneyness for snapshot in snapshots],
                dim=1,
            )
        )
        sorted_total_variance = (
            None
            if any(snapshot.sorted_total_variance is None for snapshot in snapshots)
            else torch.stack(
                [snapshot.sorted_total_variance for snapshot in snapshots],
                dim=1,
            )
        )
        self._materialized_path = QuotedSurfacePath(
            definition=definition,
            strikes=torch.stack([snapshot.strikes for snapshot in snapshots], dim=1),
            implied_vols=torch.stack([snapshot.implied_vols for snapshot in snapshots], dim=1),
            total_variance=torch.stack(
                [snapshot.total_variance for snapshot in snapshots],
                dim=1,
            ),
            option_prices=option_prices,
            sorted_log_moneyness=sorted_log_moneyness,
            sorted_total_variance=sorted_total_variance,
        )
        return self._materialized_path


def make_standard_surface_grid(
    *,
    trading_days_per_year: int = 252,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> SurfaceGridDefinition:
    """Return the default rolling bucket grid used for the fixed 3M setup."""

    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be strictly positive.")

    tenors = torch.tensor(
        [1.0, 5.0, 10.0, 21.0, 42.0, 63.0, 126.0],
        dtype=dtype,
        device=device,
    ) / float(trading_days_per_year)
    signed_delta_buckets = torch.tensor(
        [-0.10, -0.25, 0.0, 0.25, 0.10],
        dtype=dtype,
        device=device,
    )
    return SurfaceGridDefinition(
        tenors=tenors,
        signed_delta_buckets=signed_delta_buckets,
    )


def _validate_surface_tensor_shapes(
    *,
    definition: SurfaceGridDefinition,
    strikes: Tensor,
    implied_vols: Tensor,
    total_variance: Tensor,
    expect_ndim: int,
) -> None:
    expected_suffix = (definition.num_tenors(), definition.num_buckets())
    for name, value in {
        "strikes": strikes,
        "implied_vols": implied_vols,
        "total_variance": total_variance,
    }.items():
        if value.ndim != expect_ndim:
            raise ValueError(f"{name} must have ndim={expect_ndim}.")
        if value.shape[-2:] != expected_suffix:
            raise ValueError(
                f"{name} must end with shape {expected_suffix}, "
                f"got {tuple(value.shape)}."
            )


def _validate_optional_surface_tensor_shape(
    *,
    name: str,
    value: Tensor | None,
    reference: Tensor,
) -> None:
    if value is None:
        return
    if value.shape != reference.shape:
        raise ValueError(f"{name} must match shape {tuple(reference.shape)}.")


def _validate_sorted_surface_cache(
    *,
    sorted_log_moneyness: Tensor | None,
    sorted_total_variance: Tensor | None,
    reference: Tensor,
) -> None:
    if sorted_log_moneyness is None and sorted_total_variance is None:
        return
    if sorted_log_moneyness is None or sorted_total_variance is None:
        raise ValueError(
            "sorted_log_moneyness and sorted_total_variance must be provided together."
        )
    if sorted_log_moneyness.shape != reference.shape:
        raise ValueError(
            "sorted_log_moneyness must match the surface tensor shape."
        )
    if sorted_total_variance.shape != reference.shape:
        raise ValueError(
            "sorted_total_variance must match the surface tensor shape."
        )
