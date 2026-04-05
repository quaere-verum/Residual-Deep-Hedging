from __future__ import annotations

import pandas as pd

from common import ROOT, feature_label, fmt_float, model_family_label, write_table


def main() -> None:
    univariate = pd.read_csv(
        ROOT / "outputs/rerun_final_entropic_residual_mapping_seed_robustness/2026-04-03/10-27-01/univariate_seed_summary.csv"
    )
    multivariate = pd.read_csv(
        ROOT / "outputs/rerun_final_entropic_residual_mapping_seed_robustness/2026-04-03/10-27-01/multivariate_seed_summary.csv"
    )

    uni_df = pd.DataFrame(
        {
            "Feature": univariate["feature"].map(feature_label),
            "Mean $R^2$": univariate["mean_r2"].map(fmt_float),
            "Std": univariate["std_r2"].map(fmt_float),
        }
    )
    multi_df = pd.DataFrame(
        {
            "Model family": multivariate["model_family"].map(model_family_label),
            "Mean $R^2$": multivariate["mean_r2"].map(fmt_float),
            "Std": multivariate["std_r2"].map(fmt_float),
        }
    )

    write_table(
        df=uni_df,
        output_name="mapping_seed_univariate.tex",
        caption="Seed-robustness summary for the stabilized entropic univariate explanatory-power diagnostics.",
        label="tab:mapping-seed-univariate",
        column_format="lcc",
    )
    write_table(
        df=multi_df,
        output_name="mapping_seed_multivariate.tex",
        caption="Seed-robustness summary for the stabilized entropic multivariate surrogate fits.",
        label="tab:mapping-seed-multivariate",
        column_format="lcc",
    )


if __name__ == "__main__":
    main()
