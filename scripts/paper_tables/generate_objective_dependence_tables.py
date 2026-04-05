from __future__ import annotations

import pandas as pd

from common import ROOT, delta_bucket_label, feature_label, fmt_float, model_family_label, write_table


def main() -> None:
    univariate = pd.read_csv(
        ROOT / "outputs/rerun_final_objective_mapping_comparison/2026-04-03/10-00-19/univariate_comparison.csv"
    )
    multivariate = pd.read_csv(
        ROOT / "outputs/rerun_final_objective_mapping_comparison/2026-04-03/10-00-19/multivariate_comparison.csv"
    )
    delta_buckets = pd.read_csv(
        ROOT / "outputs/final_objective_practitioner_comparison/2026-04-03/10-26-40/delta_bucket_summary.csv"
    )

    uni_pivot = (
        univariate.pivot(index="feature", columns="objective", values="r2")
        .loc[["bs_vega", "time_to_maturity", "bs_delta", "log_moneyness", "inventory", "implied_vol", "bs_gamma"]]
        .reset_index()
    )
    uni_df = pd.DataFrame(
        {
            "Feature": uni_pivot["feature"].map(feature_label),
            "MSE $R^2$": uni_pivot["MSE"].map(fmt_float),
            "Entropic $R^2$": uni_pivot["EntropicStable"].map(fmt_float),
        }
    )

    multi_pivot = multivariate.pivot(index="model_family", columns="objective", values="r2").reset_index()
    multi_df = pd.DataFrame(
        {
            "Model family": multi_pivot["model_family"].map(model_family_label),
            "MSE $R^2$": multi_pivot["MSE"].map(fmt_float),
            "Entropic $R^2$": multi_pivot["EntropicStable"].map(fmt_float),
        }
    )

    bucket_order = ["[-1.0, -0.8]", "[-0.8, -0.6]", "[-0.6, -0.4]", "[-0.4, -0.2]", "[-0.2, 0.0]"]
    delta_pivot = (
        delta_buckets.pivot(index="delta_bucket", columns="label", values="mean_residual_correction")
        .reindex(bucket_order)
        .reset_index()
    )
    delta_df = pd.DataFrame(
        {
            "Black--Scholes delta bucket": delta_pivot["delta_bucket"].map(delta_bucket_label),
            "MSE correction": delta_pivot["MSE"].map(fmt_float),
            "Entropic correction": delta_pivot["EntropicStable"].map(fmt_float),
        }
    )

    write_table(
        df=uni_df,
        output_name="objective_univariate.tex",
        caption="Univariate explanatory power of the residual correction under MSE and stabilized entropic risk.",
        label="tab:objective-univariate",
        column_format="lcc",
    )
    write_table(
        df=multi_df,
        output_name="objective_multivariate.tex",
        caption="Grouped multivariate surrogate fits under MSE and stabilized entropic risk.",
        label="tab:objective-multivariate",
        column_format="lcc",
    )
    write_table(
        df=delta_df,
        output_name="objective_delta_buckets.tex",
        caption="Mean residual correction by Black--Scholes delta bucket under MSE and stabilized entropic risk.",
        label="tab:objective-delta-buckets",
        column_format="lcc",
    )


if __name__ == "__main__":
    main()
