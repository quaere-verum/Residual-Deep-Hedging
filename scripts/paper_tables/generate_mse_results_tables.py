from __future__ import annotations

import pandas as pd

from common import ROOT, delta_bucket_label, feature_label, fmt_float, model_family_label, tenor_bucket_label, write_table, write_table_panel


def main() -> None:
    univariate = pd.read_csv(
        ROOT / "outputs/final_mse_residual_mapping_seed42_64x4/2026-04-02/00-45-06/univariate_explanatory_power.csv"
    ).sort_values("r2", ascending=False)
    multivariate = pd.read_csv(
        ROOT / "outputs/final_mse_residual_mapping_seed42_64x4/2026-04-02/00-45-06/multivariate_explanatory_power.csv"
    ).sort_values("r2", ascending=False)
    delta_buckets = pd.read_csv(
        ROOT / "outputs/final_objective_practitioner_comparison/2026-04-03/10-26-40/delta_bucket_summary.csv"
    )
    tenor_buckets = pd.read_csv(
        ROOT / "outputs/final_objective_practitioner_comparison/2026-04-03/10-26-40/tenor_bucket_summary.csv"
    )

    mse_delta = delta_buckets[delta_buckets["label"] == "MSE"].copy()
    mse_tenor = tenor_buckets[tenor_buckets["label"] == "MSE"].copy()

    uni_df = pd.DataFrame(
        {
            "Feature": univariate["feature"].map(feature_label),
            "$R^2$": univariate["r2"].map(fmt_float),
            "Correlation": univariate["correlation"].map(fmt_float),
        }
    )
    multi_df = pd.DataFrame(
        {
            "Model family": multivariate["model_family"].map(model_family_label),
            "$R^2$": multivariate["r2"].map(fmt_float),
        }
    )
    delta_df = pd.DataFrame(
        {
            "Black--Scholes delta bucket": mse_delta["delta_bucket"].map(delta_bucket_label),
            "Mean correction": mse_delta["mean_residual_correction"].map(fmt_float),
            "Mean learned hedge": mse_delta["mean_residual_delta"].map(fmt_float),
        }
    )
    tenor_df = pd.DataFrame(
        {
            "Tenor bucket": mse_tenor["tenor_bucket"].map(tenor_bucket_label),
            "Mean correction": mse_tenor["mean_residual_correction"].map(fmt_float),
            "Mean abs. correction": mse_tenor["mean_abs_residual_correction"].map(fmt_float),
        }
    )

    write_table(
        df=uni_df,
        output_name="mse_univariate.tex",
        caption="Univariate explanatory power for the MSE residual correction.",
        label="tab:mse-univariate",
        column_format="lcc",
    )
    write_table(
        df=multi_df,
        output_name="mse_multivariate.tex",
        caption="Grouped multivariate surrogate fits for the MSE residual correction.",
        label="tab:mse-multivariate",
        column_format="lc",
    )
    write_table_panel(
        tables=[
            (delta_df, "Panel A: Delta buckets", "lcc"),
            (tenor_df, "Panel B: Tenor buckets", "lcc"),
        ],
        output_name="mse_practitioner_buckets.tex",
        caption="Practitioner-facing summaries of the MSE residual correction.",
        label="tab:mse-practitioner",
    )


if __name__ == "__main__":
    main()
