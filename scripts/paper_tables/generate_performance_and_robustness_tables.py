from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import ROOT, architecture_label, fmt_float, fmt_signed, write_table


def _load(path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / path)


def _architecture_table(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Architecture": df["hidden_sizes"].map(architecture_label),
            "Black--Scholes risk": df["reeval_risk_bs_delta"].map(fmt_float),
            "Deep $-\\,$BS": df["reeval_deep_minus_bs_risk"].map(fmt_signed),
            "Residual $-\\,$BS": df["reeval_residual_minus_bs_risk"].map(fmt_signed),
            "Deep turnover": df["reeval_turnover_deep"].map(fmt_float),
            "Residual turnover": df["reeval_turnover_residual"].map(fmt_float),
        }
    )
    return out


def _seed_table(mse: pd.DataFrame, ent: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for objective, source in [("MSE", mse), ("Entropic", ent)]:
        rows.append(
            {
                "Objective": objective,
                "Policy": "Deep",
                "Mean $\\Delta$risk vs BS": fmt_signed(source.loc[source["metric"] == "reeval_deep_minus_bs_risk", "mean"].iloc[0]),
                "Std": fmt_float(source.loc[source["metric"] == "reeval_deep_minus_bs_risk", "std"].iloc[0]),
                "Min": fmt_signed(source.loc[source["metric"] == "reeval_deep_minus_bs_risk", "min"].iloc[0]),
                "Max": fmt_signed(source.loc[source["metric"] == "reeval_deep_minus_bs_risk", "max"].iloc[0]),
            }
        )
        rows.append(
            {
                "Objective": objective,
                "Policy": "Residual",
                "Mean $\\Delta$risk vs BS": fmt_signed(source.loc[source["metric"] == "reeval_residual_minus_bs_risk", "mean"].iloc[0]),
                "Std": fmt_float(source.loc[source["metric"] == "reeval_residual_minus_bs_risk", "std"].iloc[0]),
                "Min": fmt_signed(source.loc[source["metric"] == "reeval_residual_minus_bs_risk", "min"].iloc[0]),
                "Max": fmt_signed(source.loc[source["metric"] == "reeval_residual_minus_bs_risk", "max"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    mse_arch = _load("outputs/final_mse_robustness_analysis_ordered/2026-04-02/00-56-01/architecture_summary.csv")
    ent_arch = _load("outputs/rerun_final_entropic_robustness_analysis/2026-04-03/03-04-18/architecture_summary.csv")
    mse_seed = _load("outputs/final_mse_robustness_analysis_ordered/2026-04-02/00-56-01/seed_summary.csv")
    ent_seed = _load("outputs/rerun_final_entropic_robustness_analysis/2026-04-03/03-04-18/seed_summary.csv")

    write_table(
        df=_architecture_table(mse_arch),
        output_name="performance_architecture_mse.tex",
        caption="Pooled reevaluation architecture sweep under the MSE objective.",
        label="tab:architecture-mse",
        column_format="lccccc",
    )
    write_table(
        df=_architecture_table(ent_arch),
        output_name="performance_architecture_entropic.tex",
        caption="Pooled reevaluation architecture sweep under stabilized entropic risk.",
        label="tab:architecture-entropic",
        column_format="lccccc",
    )
    write_table(
        df=_seed_table(mse_seed, ent_seed),
        output_name="performance_seed_robustness.tex",
        caption="Main-architecture pooled reevaluation seed robustness by objective and policy.",
        label="tab:seed-robustness",
        column_format="llcccc",
    )


if __name__ == "__main__":
    main()
