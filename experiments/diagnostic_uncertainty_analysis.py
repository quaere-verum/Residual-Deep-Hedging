from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "feature_log_moneyness",
    "feature_time_to_maturity",
    "feature_inventory",
    "feature_implied_vol",
    "feature_bs_delta",
    "feature_bs_gamma",
    "feature_bs_vega",
]

FEATURE_LABELS = {
    "feature_log_moneyness": "log-moneyness",
    "feature_time_to_maturity": "time to maturity",
    "feature_inventory": "inventory",
    "feature_implied_vol": "implied vol",
    "feature_bs_delta": "BS delta",
    "feature_bs_gamma": "BS gamma",
    "feature_bs_vega": "BS vega",
}

DATASET_SPECS = [
    ("Explicit residual", "MSE", Path("analysis/main/mse/on_policy_feature_frame.csv")),
    ("Explicit residual", "Entropic", Path("analysis/main/entropic/on_policy_feature_frame.csv")),
    ("Implied residual", "MSE", Path("analysis/implied/main/mse/on_policy_feature_frame.csv")),
    ("Implied residual", "Entropic", Path("analysis/implied/main/entropic/on_policy_feature_frame.csv")),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate uncertainty for key residual-diagnostic quantities using a "
            "path-level bootstrap on the saved on-policy feature frames."
        )
    )
    parser.add_argument(
        "--source-run-dir",
        type=Path,
        required=True,
        help="Paper suite run directory containing analysis/main and analysis/implied outputs.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Destination CSV path for the summary table.",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=200,
        help="Number of stratified path-bootstrap replications.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed for bootstrap resampling.",
    )
    parser.add_argument(
        "--diagnostic-batch-size",
        type=int,
        default=4096,
        help=(
            "Diagnostic simulation batch size used when exporting the on-policy feature "
            "frames. This is needed to reconstruct path identifiers."
        ),
    )
    return parser.parse_args()


def _weighted_r2_univariate(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    weight_sum = float(w.sum())
    if weight_sum <= 0.0:
        raise ValueError("Weighted regression received zero total weight.")

    x_mean = float(np.dot(w, x) / weight_sum)
    y_mean = float(np.dot(w, y) / weight_sum)
    x_centered = x - x_mean
    y_centered = y - y_mean

    sxx = float(np.dot(w, x_centered * x_centered))
    if sxx < 1e-14:
        fitted = np.full_like(y, y_mean)
    else:
        beta_1 = float(np.dot(w, x_centered * y_centered) / sxx)
        beta_0 = y_mean - beta_1 * x_mean
        fitted = beta_0 + beta_1 * x

    ss_res = float(np.dot(w, (y - fitted) ** 2))
    ss_tot = float(np.dot(w, (y - y_mean) ** 2))
    return 0.0 if ss_tot < 1e-14 else 1.0 - ss_res / ss_tot


def _weighted_r2_multivariate(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    weight_sum = float(w.sum())
    if weight_sum <= 0.0:
        raise ValueError("Weighted regression received zero total weight.")

    design = np.column_stack([np.ones(y.shape[0]), x])
    sqrt_w = np.sqrt(w)
    design_weighted = design * sqrt_w[:, None]
    y_weighted = y * sqrt_w
    coefficients, _, _, _ = np.linalg.lstsq(design_weighted, y_weighted, rcond=None)
    fitted = design @ coefficients

    y_mean = float(np.dot(w, y) / weight_sum)
    ss_res = float(np.dot(w, (y - fitted) ** 2))
    ss_tot = float(np.dot(w, (y - y_mean) ** 2))
    return 0.0 if ss_tot < 1e-14 else 1.0 - ss_res / ss_tot


def _attach_path_ids(frame: pd.DataFrame, diagnostic_batch_size: int) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["_path_local"] = enriched.groupby(["batch_idx", "t"]).cumcount()
    path_lengths = enriched.groupby(["batch_idx", "_path_local"]).size()
    if path_lengths.empty or int(path_lengths.min()) != int(path_lengths.max()):
        raise RuntimeError("Unable to reconstruct constant-length diagnostic paths.")
    enriched["path_id"] = (
        enriched["batch_idx"].astype(int) * diagnostic_batch_size + enriched["_path_local"].astype(int)
    )
    return enriched


def _bootstrap_weights(
    path_ids: np.ndarray,
    *,
    diagnostic_batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    weights_by_path = np.zeros(int(path_ids.max()) + 1, dtype=int)
    batch_ids = np.unique(path_ids // diagnostic_batch_size)
    for batch_id in batch_ids:
        batch_path_ids = np.unique(path_ids[(path_ids // diagnostic_batch_size) == batch_id])
        sampled_indices = rng.integers(0, batch_path_ids.shape[0], size=batch_path_ids.shape[0])
        counts = np.bincount(sampled_indices, minlength=batch_path_ids.shape[0])
        weights_by_path[batch_path_ids] = counts
    return weights_by_path[path_ids].astype(float)


def _dataset_summary(
    object_name: str,
    objective: str,
    frame_path: Path,
    bootstrap_reps: int,
    seed: int,
    diagnostic_batch_size: int,
) -> dict[str, object]:
    frame = pd.read_csv(
        frame_path,
        usecols=["batch_idx", "t", "residual_correction"] + FEATURE_COLUMNS,
    )
    frame = _attach_path_ids(frame, diagnostic_batch_size=diagnostic_batch_size)

    y = frame["residual_correction"].to_numpy(dtype=float)
    x = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    path_ids = frame["path_id"].to_numpy(dtype=int)
    point_weights = np.ones_like(y)

    point_r2 = {
        feature: _weighted_r2_univariate(frame[feature].to_numpy(dtype=float), y, point_weights)
        for feature in FEATURE_COLUMNS
    }
    leading_feature = max(point_r2, key=point_r2.get)
    point_full_r2 = _weighted_r2_multivariate(x, y, point_weights)

    rng = np.random.default_rng(seed)
    bootstrap_leading_r2: list[float] = []
    bootstrap_full_r2: list[float] = []
    top_rank_counts = {feature: 0 for feature in FEATURE_COLUMNS}

    for _ in range(bootstrap_reps):
        bootstrap_w = _bootstrap_weights(
            path_ids,
            diagnostic_batch_size=diagnostic_batch_size,
            rng=rng,
        )
        boot_r2 = {}
        for feature_idx, feature in enumerate(FEATURE_COLUMNS):
            boot_r2[feature] = _weighted_r2_univariate(x[:, feature_idx], y, bootstrap_w)
        bootstrap_leading_r2.append(boot_r2[leading_feature])
        bootstrap_full_r2.append(_weighted_r2_multivariate(x, y, bootstrap_w))
        top_rank_counts[max(boot_r2, key=boot_r2.get)] += 1

    leading_low, leading_high = np.quantile(bootstrap_leading_r2, [0.025, 0.975])
    full_low, full_high = np.quantile(bootstrap_full_r2, [0.025, 0.975])

    return {
        "object": object_name,
        "objective": objective,
        "leading_feature": FEATURE_LABELS[leading_feature],
        "leading_feature_r2": point_r2[leading_feature],
        "leading_feature_r2_ci_low": float(leading_low),
        "leading_feature_r2_ci_high": float(leading_high),
        "leading_feature_top_share": float(top_rank_counts[leading_feature] / bootstrap_reps),
        "full_r2": point_full_r2,
        "full_r2_ci_low": float(full_low),
        "full_r2_ci_high": float(full_high),
        "bootstrap_replications": int(bootstrap_reps),
        "n_paths": int(np.unique(path_ids).shape[0]),
    }


def main() -> None:
    args = _parse_args()
    rows = []
    for object_name, objective, relative_path in DATASET_SPECS:
        rows.append(
            _dataset_summary(
                object_name=object_name,
                objective=objective,
                frame_path=args.source_run_dir / relative_path,
                bootstrap_reps=args.bootstrap_reps,
                seed=args.seed,
                diagnostic_batch_size=args.diagnostic_batch_size,
            )
        )

    summary = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_csv, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
