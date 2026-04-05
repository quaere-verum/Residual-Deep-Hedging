from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from common import ROOT, fmt_float, fmt_int, policy_architecture_label, write_table


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    mse = _load_yaml(ROOT / "conf" / "european_put_mvp_final_mse.yaml")
    ent = _load_yaml(ROOT / "conf" / "european_put_mvp_final_entropic.yaml")

    common_rows = [
        ("Underlying spot", fmt_float(mse["spot"], 1)),
        ("Strike", fmt_float(mse["strike"], 1)),
        ("Maturity", fmt_float(mse["maturity"], 2)),
        ("Base transaction cost rate", fmt_float(mse["transaction_cost_rate"], 3)),
        ("Number of hedge dates", fmt_int(mse["n_hedge_dates"])),
        ("Main architecture", "64x4"),
        ("Policy architecture", policy_architecture_label(mse["deep_policy_architecture"])),
        (
            "Residual features",
            "log-moneyness, time to maturity, inventory, implied volatility, Black--Scholes delta, Black--Scholes gamma, Black--Scholes vega",
        ),
        ("Benchmark hedge", "pathwise implied-volatility Black--Scholes delta"),
        ("Market model", "Heston-type stochastic volatility"),
    ]
    common_df = pd.DataFrame(common_rows, columns=["Setting", "Value"])

    training_rows = [
        ("Objective", "MSE", "Entropic ($\\lambda=1$)"),
        ("Train iterations", fmt_int(mse["train_iterations"]), fmt_int(ent["train_iterations"])),
        ("Train batch size", fmt_int(mse["train_batch_size"]), fmt_int(ent["train_batch_size"])),
        ("Validation batch size", fmt_int(mse["val_batch_size"]), fmt_int(ent["val_batch_size"])),
        ("Evaluation batch size", fmt_int(mse["eval_batch_size"]), fmt_int(ent["eval_batch_size"])),
        ("Learning rate", fmt_float(mse["learning_rate"], 3), fmt_float(ent["learning_rate"], 3)),
        ("Validate every", fmt_int(mse["validate_every"]), fmt_int(ent["validate_every"])),
        (
            "Early-stopping patience",
            fmt_int(mse["early_stopping_patience"]),
            fmt_int(ent["early_stopping_patience"]),
        ),
        (
            "Early-stopping warmup",
            fmt_int(mse["early_stopping_warmup"]),
            fmt_int(ent["early_stopping_warmup"]),
        ),
        ("LR patience", fmt_int(mse["lr_patience"]), fmt_int(ent["lr_patience"])),
        ("CRN refresh frequency", fmt_int(mse["crn_refresh_freq"]), fmt_int(ent["crn_refresh_freq"])),
    ]
    training_df = pd.DataFrame(training_rows, columns=["Parameter", "MSE", "Entropic"])

    write_table(
        df=common_df,
        output_name="experimental_setup_common.tex",
        caption="Common experimental setup used throughout the paper.",
        label="tab:experimental-setup-common",
        column_format="p{0.38\\linewidth}p{0.52\\linewidth}",
    )
    write_table(
        df=training_df,
        output_name="experimental_setup_training.tex",
        caption="Final training configurations used for the reported MSE and entropic results.",
        label="tab:experimental-setup-training",
        column_format="p{0.38\\linewidth}cc",
    )


if __name__ == "__main__":
    main()
