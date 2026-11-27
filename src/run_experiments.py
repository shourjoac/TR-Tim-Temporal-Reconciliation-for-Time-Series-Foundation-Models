"""
run_experiments.py - Reconcile the saved base forecasts and produce all result tables.

What it does:
    1. Load the working table of base forecasts written by forecast.py.
    2. Apply bottom-up, OLS and structural WLS reconciliation (timed) and save
       the extended working table (base + bu + ols + wls rows).
    3. Compute the metrics and write the tables:
         Table A - accuracy: MAE and MASE, rows = level, columns = method
         Table B - incoherence of the base forecasts: mean / median / max gap %
                   (plus a check that the reconciled methods have gap ~ 0)
         per-client MAE and MASE (for Experiment 3)
         count of negative forecasts per method
         timing: forecasting vs reconciliation
    No model is run here; it only takes seconds.

Reads:
    outputs/<DATASET>/forecasts.parquet           (base forecasts)
    outputs/<DATASET>/timing.json                 (forecasting time)
    data/processed/<DATASET>/*.parquet            (for the MASE scale)
Writes:
    outputs/<DATASET>/forecasts.parquet           (now also with bu / ols / wls rows)
    outputs/<DATASET>/timing.json                 (adds reconciliation time)
    outputs/<DATASET>/tables/*.csv and *.md
    (in DEBUG mode everything is read from / written to outputs/<DATASET>/debug/)

How to run (from the project root):
    .venv/bin/python src/run_experiments.py
    TRTIM_DEBUG=1 .venv/bin/python src/run_experiments.py     # on the debug forecasts
"""

import json
import time

import pandas as pd

import config
from forecast import load_processed_tables
from metrics import (
    gap_percent,
    gap_summary,
    mae_per_client,
    mae_table,
    mase_per_client,
    mase_table,
    seasonal_naive_scale,
)
from reconcile import count_negative, reconcile_working_table


def to_markdown(table: pd.DataFrame, digits: int = 3) -> str:
    """
    Format a DataFrame as a GitHub markdown table (no extra packages needed).

    Args:
        table: the table to format; its index becomes the first column.
        digits: decimals shown for floats.

    Returns:
        The markdown text.
    """
    table = table.reset_index()
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    divider = "|" + "---|" * len(table.columns)
    rows = []
    for _, row in table.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows]) + "\n"


def save_table(table: pd.DataFrame, name: str, title: str, digits: int = 3) -> None:
    """
    Save a table as tables/<name>.csv and tables/<name>.md (with a title line) and print it.

    Args:
        table: the table to save.
        name: file name without extension.
        title: one-line description written above the markdown table.
        digits: decimals shown in the markdown version (the CSV keeps full precision).
    """
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES_DIR / f"{name}.csv")
    markdown = f"**{title}**\n\n{to_markdown(table, digits)}"
    (config.TABLES_DIR / f"{name}.md").write_text(markdown)
    print(f"\n{markdown}")


def main() -> None:
    """Reconcile, compute all metrics and save every table."""
    # --- 1. Load the base forecasts -----------------------------------------
    forecasts = pd.read_parquet(config.FORECASTS_FILE)
    base = forecasts[forecasts["method"] == "base"]
    print(f"Loaded {len(base)} base forecasts: {base['client'].nunique()} clients x "
          f"{base['origin'].nunique()} origins")

    # --- 2. Reconcile (timed) and save the extended working table -----------
    start = time.time()
    forecasts = reconcile_working_table(base)
    reconcile_seconds = time.time() - start
    forecasts.to_parquet(config.FORECASTS_FILE)

    timing = json.loads(config.TIMING_FILE.read_text()) if config.TIMING_FILE.exists() else {}
    timing["reconcile_seconds_total"] = round(reconcile_seconds, 3)
    config.TIMING_FILE.write_text(json.dumps(timing, indent=2))

    # --- 3a. Table A: accuracy ----------------------------------------------
    save_table(mae_table(forecasts), "table_a_mae",
               f"Table A1 - MAE ({config.UNIT}) by level and method (lower is better)", digits=2)

    tables = load_processed_tables()
    scale = seasonal_naive_scale(tables, config.TEST_ORIGINS[0])
    client_errors = mase_per_client(mae_per_client(forecasts), scale)
    save_table(mase_table(client_errors), "table_a_mase",
               "Table A2 - MASE (mean over clients; < 1 beats 'same time last week')")

    # --- 3b. Table B: incoherence --------------------------------------------
    gaps = gap_percent(forecasts)
    summary = gap_summary(gaps)
    save_table(summary.loc["base"], "table_b_gap_base",
               "Table B - Gap % between levels, base TimesFM-3 forecasts")
    # Reconciled forecasts should be coherent: their largest gap must be ~0 (floating-point noise).
    reconciled_max = summary["max"].unstack("pair").drop(index="base")
    save_table(reconciled_max, "table_b_gap_reconciled_max",
               "Check - largest gap % after reconciliation (should be ~0)", digits=10)

    # --- 3c. Per-client table (Experiment 3) ---------------------------------
    client_errors.to_csv(config.TABLES_DIR / "per_client_errors.csv", index=False)
    print(f"\nPer-client MAE/MASE saved ({len(client_errors)} rows) to per_client_errors.csv")

    # --- 3d. Negative forecasts and timing -----------------------------------
    negatives = count_negative(forecasts).rename("n_negative").to_frame()
    negatives["share_pct"] = negatives["n_negative"] / forecasts.groupby("method").size() * 100
    save_table(negatives, "negative_counts", "Number of negative forecasts per method (not clipped)", digits=4)

    timing_table = pd.DataFrame({
        "seconds": [timing.get("forecast_seconds_total"), timing["reconcile_seconds_total"]],
    }, index=pd.Index(["forecasting (TimesFM-3)", "reconciliation (bu + ols + wls)"], name="step"))
    save_table(timing_table, "timing", f"Timing ({timing.get('device', 'unknown device')})", digits=3)


if __name__ == "__main__":
    main()
