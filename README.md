# ResHedge

ResHedge is a PyTorch research codebase for studying **deep hedging as a benchmark-relative residual correction to Black--Scholes delta hedging**.

The repository contains:

- the core `reshedge` Python package under [`src/reshedge`](src/reshedge),
- experiment entry points and Hydra configs for the empirical study under [`experiments`](experiments) and [`conf`](conf),
- unit tests under [`tests`](tests).

The current paper focuses on a single-stock European put hedged under transaction costs, with:

- an outer Heston data-generating model,
- a Black--Scholes benchmark built from market-implied volatility for the option being hedged,
- three hedge classes: Black--Scholes delta, direct deep hedging, and residual deep hedging,
- both MSE and stabilized entropic training objectives.

## Repository Layout

- [`src/reshedge`](src/reshedge): reusable library code for markets, products, pricing, policies, execution, training, and evaluation.
- [`experiments/european_put_mvp.py`](experiments/european_put_mvp.py): train and evaluate a single European-put hedging run.
- [`experiments/paper_result_suite.py`](experiments/paper_result_suite.py): main multi-run experiment suite used for the paper.
- [`experiments/residual_mapping_analysis.py`](experiments/residual_mapping_analysis.py): interpret the learned residual correction.
- [`experiments/implied_residual_mapping_analysis.py`](experiments/implied_residual_mapping_analysis.py): interpret the residual implied by the direct deep hedge.
- [`experiments/pnl_decomposition_analysis.py`](experiments/pnl_decomposition_analysis.py): decompose terminal hedging PnL into benchmark-relevant components.
- [`experiments/main_heatmap_suite.py`](experiments/main_heatmap_suite.py): produce paper-ready correction heatmaps.
- [`conf`](conf): Hydra configs for training, diagnostics, and the paper suite.

## Installation

The project targets **Python 3.12+**.

### Option 1: `uv` (recommended)

```bash
uv sync --dev
```

This installs the package in editable mode together with the development dependencies. The `pyproject.toml` is set up so that `uv` can resolve the CUDA-enabled PyTorch wheel index directly.

### Option 2: `venv` + `pip`

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

If you install PyTorch manually, make sure the version is compatible with your CUDA setup if you intend to run the GPU configs.

## Quick Start

Run a single weekly MSE training job:

```bash
python experiments/european_put_mvp.py --config-name european_put_mvp_final_mse_weekly_cuda
```

Run the entropic version:

```bash
python experiments/european_put_mvp.py --config-name european_put_mvp_final_entropic_weekly_cuda
```

Hydra writes outputs to timestamped directories under `outputs/<job-name>/<date>/<time>/`.

Each training run produces a `summary.json` with pooled reevaluation metrics for:

- `bs_delta`,
- `deep`,
- `residual`.

## Reproducing the Main Weekly Paper Suite

The main experiment suite for the paper is orchestrated by [`paper_result_suite.py`](experiments/paper_result_suite.py).

To run the weekly CUDA-backed version used for the current paper:

```bash
python experiments/paper_result_suite.py \
  mse_config_name=european_put_mvp_final_mse_weekly_cuda \
  entropic_config_name=european_put_mvp_final_entropic_weekly_cuda
```

This suite trains and reevaluates:

- an architecture sweep,
- a seed sweep,
- a transaction-cost ablation,
- a benchmark-observation ablation,
- a vanilla product cross-section over strikes and maturities,
- explicit residual diagnostics,
- implied residual diagnostics for the direct deep hedge,
- comparison bundles used by the paper tables and figures.

The main suite outputs include:

- `suite_performance_summary.csv`,
- `product_performance_summary.csv`,
- `analysis/main/...`,
- `analysis/implied/...`,
- `comparison/...`,
- `suite_manifest.json`.

If you want a faster smoke test of the workflow, you can enable the smoke overrides:

```bash
python experiments/paper_result_suite.py \
  mse_config_name=european_put_mvp_final_mse_weekly_cuda \
  entropic_config_name=european_put_mvp_final_entropic_weekly_cuda \
  smoke_enabled=true
```

## Additional Diagnostics

The paper also uses several post-hoc diagnostics on the main weekly runs.

### Residual mapping analysis

For an explicit residual model:

```bash
python experiments/residual_mapping_analysis.py source_run_dir=/path/to/run
```

For the residual implied by the direct deep hedge:

```bash
python experiments/implied_residual_mapping_analysis.py source_run_dir=/path/to/run
```

These scripts export feature-level explanatory-power tables, diagnostic surfaces, bucket summaries, and plot-ready CSV files.

### PnL decomposition

```bash
python experiments/pnl_decomposition_analysis.py
```

This produces component summaries and figures that separate terminal outcomes into terms such as option payoff, gross hedging PnL, transaction costs, and net PnL.

### Heatmap suite

```bash
python experiments/main_heatmap_suite.py \
  weekly_suite_dir=/path/to/paper_result_suite_output
```

This generates side-by-side heatmaps for:

- the explicit residual correction,
- the implied residual correction of the direct deep hedge,
- both MSE and stabilized entropic objectives.

## Configuration Notes

- Hydra configs live in [`conf`](conf).
- The weekly paper configs are:
  - [`european_put_mvp_final_mse_weekly_cuda.yaml`](conf/european_put_mvp_final_mse_weekly_cuda.yaml)
  - [`european_put_mvp_final_entropic_weekly_cuda.yaml`](conf/european_put_mvp_final_entropic_weekly_cuda.yaml)
- The suite configuration is in [`paper_result_suite.yaml`](conf/paper_result_suite.yaml).

The codebase is organized so that the **paper-level numbers live in experiment outputs**, while the **general-purpose mechanics live in `src/reshedge`**.

## Testing

Run the test suite with:

```bash
pytest
```

The tests cover pricing, products, risk measures, policies, trainer behavior, hedging execution, and several experiment-level invariants.

## Practical Notes

- The full weekly suite is computationally heavy and is best run on a CUDA-capable GPU.
- Daily hedging experiments are substantially more expensive than weekly ones.

