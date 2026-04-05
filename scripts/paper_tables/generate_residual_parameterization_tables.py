from __future__ import annotations

import pandas as pd

from common import write_table


def main() -> None:
    rows = [
        (
            "On-policy feature frame",
            "Observed state, inventory, Black--Scholes observables, residual correction",
            "Anchors interpretation on the states actually visited by the policy",
        ),
        (
            "Univariate explanatory power",
            "Single-feature regressions for the residual correction",
            "Identifies the dominant state variables driving the correction",
        ),
        (
            "Multivariate explanatory power",
            "Grouped linear surrogates using local, market, and inventory features",
            "Measures how compressible the learned correction is",
        ),
        (
            "On-policy correction surfaces",
            "Residual correction as a function of spot and time to maturity",
            "Shows where the hedge departs from Black--Scholes across state space",
        ),
        (
            "Inventory-response slices",
            "Correction as current inventory is varied at fixed states",
            "Tests whether the learned hedge reacts materially to current holdings",
        ),
        (
            "Practitioner bucket summaries",
            "Correction by delta, vega, and tenor buckets",
            "Connects the learned correction to desk-facing hedge language",
        ),
    ]
    df = pd.DataFrame(rows, columns=["Diagnostic object", "Content", "Interpretation target"])
    write_table(
        df=df,
        output_name="residual_parameterization_diagnostics.tex",
        caption="Diagnostic objects used to interpret the learned residual correction.",
        label="tab:residual-diagnostics",
        column_format="p{0.23\\linewidth}p{0.30\\linewidth}p{0.37\\linewidth}",
    )


if __name__ == "__main__":
    main()
