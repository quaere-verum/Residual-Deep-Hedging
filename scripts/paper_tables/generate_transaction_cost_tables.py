from __future__ import annotations

import pandas as pd

from common import ROOT, delta_bucket_label, feature_label, fmt_float, fmt_signed, write_table


def main() -> None:
    ablation = pd.read_csv(
        ROOT / "outputs/rerun_final_entropic_robustness_analysis/2026-04-03/03-04-18/ablation_summary.csv"
    )
    univariate = pd.read_csv(
        ROOT / "outputs/rerun_final_entropic_cost_mapping_comparison/2026-04-03/10-26-40/univariate_comparison.csv"
    )
    delta_buckets = pd.read_csv(
        ROOT / "outputs/final_entropic_cost_practitioner_comparison/2026-04-03/10-27-01/delta_bucket_summary.csv"
    )

    low_cost_row = pd.read_csv(
        ROOT / "outputs/rerun_final_entropic_robustness_analysis/2026-04-03/03-04-18/architecture_summary.csv"
    )
    low_main = low_cost_row[low_cost_row["hidden_sizes"] == "64x64x64x64"].iloc[0]
    high_main = ablation.iloc[0]
    performance_df = pd.DataFrame(
        [
            {
                "Cost rate": "0.001",
                "Black--Scholes risk": fmt_float(low_main["reeval_risk_bs_delta"]),
                "Deep $-\\,$BS": fmt_signed(low_main["reeval_deep_minus_bs_risk"]),
                "Residual $-\\,$BS": fmt_signed(low_main["reeval_residual_minus_bs_risk"]),
                "Deep turnover": fmt_float(low_main["reeval_turnover_deep"]),
                "Residual turnover": fmt_float(low_main["reeval_turnover_residual"]),
            },
            {
                "Cost rate": "0.005",
                "Black--Scholes risk": fmt_float(high_main["reeval_risk_bs_delta"]),
                "Deep $-\\,$BS": fmt_signed(high_main["reeval_deep_minus_bs_risk"]),
                "Residual $-\\,$BS": fmt_signed(high_main["reeval_residual_minus_bs_risk"]),
                "Deep turnover": fmt_float(high_main["reeval_turnover_deep"]),
                "Residual turnover": fmt_float(high_main["reeval_turnover_residual"]),
            },
        ]
    )

    uni_pivot = univariate.pivot(index="feature", columns="objective", values="r2").reset_index()
    uni_df = pd.DataFrame(
        {
            "Feature": uni_pivot["feature"].map(feature_label),
            "Low-cost $R^2$": uni_pivot["EntropicStableLowCost"].map(fmt_float),
            "High-cost $R^2$": uni_pivot["EntropicStableHighCost"].map(fmt_float),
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
            "Low-cost correction": delta_pivot["EntropicStableLowCost"].map(fmt_float),
            "High-cost correction": delta_pivot["EntropicStableHighCost"].map(fmt_float),
        }
    )

    write_table(
        df=performance_df,
        output_name="transaction_cost_performance.tex",
        caption="Pooled reevaluation performance of the stabilized entropic hedge at low and high transaction costs.",
        label="tab:transaction-cost-performance",
        column_format="lccccc",
    )
    write_table(
        df=uni_df,
        output_name="transaction_cost_univariate.tex",
        caption="Univariate explanatory power of the stabilized entropic residual correction at low and high transaction costs.",
        label="tab:transaction-cost-univariate",
        column_format="lcc",
    )
    write_table(
        df=delta_df,
        output_name="transaction_cost_delta_buckets.tex",
        caption="Mean residual correction by Black--Scholes delta bucket at low and high transaction costs.",
        label="tab:transaction-cost-delta-buckets",
        column_format="lcc",
    )


if __name__ == "__main__":
    main()
