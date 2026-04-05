from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TEX_TABLES_DIR = ROOT / "tex" / "tables"


FEATURE_LABELS = {
    "bs_delta": "Black--Scholes delta",
    "bs_gamma": "Black--Scholes gamma",
    "bs_vega": "Black--Scholes vega",
    "log_moneyness": "log-moneyness",
    "time_to_maturity": "time to maturity",
    "implied_vol": "implied volatility",
    "inventory": "inventory",
}

MODEL_FAMILY_LABELS = {
    "full": "Full",
    "inventory": "Inventory only",
    "market": "Market only",
    "local": "Local state only",
    "state": "State variables",
    "inventory+market": "Inventory + market",
    "local+market": "Local state + market",
}

TENOR_BUCKET_LABELS = {
    "early": "Early",
    "mid": "Mid",
    "late": "Late",
}

POLICY_ARCHITECTURE_LABELS = {
    "shared": "shared network",
    "time_indexed": "time-indexed network",
}


def ensure_tables_dir() -> Path:
    TEX_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    return TEX_TABLES_DIR


def fmt_float(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def fmt_signed(value: float, digits: int = 3) -> str:
    return f"{float(value):+.{digits}f}"


def fmt_int(value: int | float) -> str:
    return f"{int(value)}"


def architecture_label(raw: str) -> str:
    parts = [part for part in str(raw).split("x") if part]
    if not parts:
        return str(raw)
    if len(set(parts)) == 1:
        return f"{parts[0]}x{len(parts)}"
    return str(raw)


def feature_label(raw: str) -> str:
    return FEATURE_LABELS.get(str(raw), str(raw).replace("_", " "))


def model_family_label(raw: str) -> str:
    return MODEL_FAMILY_LABELS.get(str(raw), str(raw).replace("+", " + ").replace("_", " "))


def tenor_bucket_label(raw: str) -> str:
    return TENOR_BUCKET_LABELS.get(str(raw), str(raw).replace("_", " ").title())


def policy_architecture_label(raw: str) -> str:
    return POLICY_ARCHITECTURE_LABELS.get(str(raw), str(raw).replace("_", " "))


def delta_bucket_label(raw: str) -> str:
    text = str(raw).strip()
    text = text.replace(", ", ",\\,")
    return f"${text}$"


def write_table(
    *,
    df: pd.DataFrame,
    output_name: str,
    caption: str,
    label: str,
    column_format: str | None = None,
    resize_to_width: bool = False,
) -> Path:
    output_dir = ensure_tables_dir()
    output_path = output_dir / output_name
    latex = df.to_latex(
        index=False,
        escape=False,
        column_format=column_format,
    )
    if resize_to_width:
        latex = "\\resizebox{\\linewidth}{!}{%\n" + latex + "}\n"

    wrapped = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\small\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{latex}"
        "\\end{table}\n"
    )
    output_path.write_text(wrapped, encoding="utf-8")
    return output_path


def write_table_panel(
    *,
    tables: Iterable[tuple[pd.DataFrame, str, str]],
    output_name: str,
    caption: str,
    label: str,
) -> Path:
    output_dir = ensure_tables_dir()
    output_path = output_dir / output_name

    pieces: list[str] = [
        "\\begin{table}[t]\n",
        "\\centering\n",
        "\\small\n",
        f"\\caption{{{caption}}}\n",
        f"\\label{{{label}}}\n",
    ]
    for idx, (df, panel_title, column_format) in enumerate(tables):
        if idx > 0:
            pieces.append("\\vspace{0.75em}\n")
        pieces.append(f"\\textbf{{{panel_title}}}\\\\\n")
        pieces.append(
            df.to_latex(
                index=False,
                escape=False,
                column_format=column_format,
            )
        )
    pieces.append("\\end{table}\n")
    output_path.write_text("".join(pieces), encoding="utf-8")
    return output_path
