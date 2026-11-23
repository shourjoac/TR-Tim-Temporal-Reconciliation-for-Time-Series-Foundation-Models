"""
config.py - All tunable settings for the TR-Tim project, in one place.

What it does:
    Defines constants (date ranges, filters, test origins, horizons, file paths)
    that every other script imports. Change a setting here and every script
    picks up the change. Nothing in this file does any computation.

Reads:  nothing.
Writes: nothing.

How to use:
    from config import DATA_START, TEST_ORIGINS      # when running from src/
    # or: import config; config.HORIZON["hourly"]

The reasons behind each choice are logged in DECISIONS.md (D1, D2, ...).
"""

import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Dataset and file locations (DECISIONS.md D7: one sub-folder per dataset)
# ---------------------------------------------------------------------------

# Name of the dataset being processed. Processed data and outputs are stored
# in sub-folders with this name, so runs on different datasets never overwrite
# each other.
DATASET = "uci_electricity"

# Project root folder = the folder that contains src/ (this file is src/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The raw UCI file (semicolon-separated text, ~700 MB). Not committed to git.
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "LD2011_2014.txt"

# Cleaned hourly / daily / weekly tables written by preprocess.py.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / DATASET

# Everything the experiments produce (working table, logs, tables, figures).
OUTPUT_DIR = PROJECT_ROOT / "outputs" / DATASET
# (The working table, timing, tables and figures live in RESULTS_DIR, defined under Debugging.)

# ---------------------------------------------------------------------------
# Data selection (DECISIONS.md D3, D1, D9)
# ---------------------------------------------------------------------------

DATA_START = "2012-01-01"  # drop 2011: many clients have placeholder zeros before they joined
DATA_END = "2014-12-31"    # inclusive: the last day of the dataset

N_CLIENTS = None           # None = use ALL clients that pass the zero-day filter; an int samples that many
RANDOM_SEED = 42           # makes the client sampling reproducible (only used if N_CLIENTS is an int)

MAX_ZERO_DAY_FRACTION = 0.01  # drop clients where >1% of days have a zero total (after the DST fix)

# ---------------------------------------------------------------------------
# Time hierarchy (DECISIONS.md D7: named numbers instead of hard-coded 24/7/168)
# ---------------------------------------------------------------------------

READINGS_PER_HOUR = 4      # the raw data has one reading every 15 minutes
HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7
HOURS_PER_WEEK = HOURS_PER_DAY * DAYS_PER_WEEK  # 168

# ---------------------------------------------------------------------------
# Forecasting set-up (DECISIONS.md D2)
# ---------------------------------------------------------------------------

# Test Mondays: 51 weekly forecast origins (all of 2014), each at Monday 00:00.
# 2014-01-06 is the first Monday of 2014 (so 2012-2013 is always available as history);
# 2014-12-22 is the last Monday whose full week (Mon-Sun) is inside the data.
TEST_ORIGINS = pd.date_range("2014-01-06", "2014-12-22", freq="W-MON")

# How many steps ahead to forecast at each level: one week in every case.
HORIZON = {"hourly": HOURS_PER_WEEK, "daily": DAYS_PER_WEEK, "weekly": 1}

# Maximum number of past points given to the model at each level.
# TimesFM 3.0 accepts at most 15,360 context points (_MAX_CONTEXT_LENGTH in
# timesfm3/torch/timesfm3_forecaster.py). Daily (~730+) and weekly (~105+)
# histories are far shorter, so they always use their full history.
# The hourly value is confirmed in step 4 (forecast.py); see DECISIONS.md.
CONTEXT_LEN = {"hourly": 15360, "daily": 15360, "weekly": 15360}

# Season length used by MASE's seasonal-naive baseline ("same time last week"):
# 168 hours ago, 7 days ago, and 1 week ago.
SEASONAL_PERIOD = {"hourly": HOURS_PER_WEEK, "daily": DAYS_PER_WEEK, "weekly": 1}

# TimesFM-3 model and inference settings (see forecast.py and DECISIONS.md).
MODEL_CHECKPOINT = "google/timesfm-3.0-pytorch"  # official TimesFM 3.0 weights on Hugging Face
FORECAST_BATCH_SIZE = 32   # series per forward pass; lower it if the GPU runs out of memory

# ---------------------------------------------------------------------------
# Debugging
# ---------------------------------------------------------------------------

# If True, forecast.py only uses the first 2 clients and the first 2 origins,
# so the whole pipeline can be tested in a few minutes (even on CPU).
# Preprocessing always keeps all clients; DEBUG only shrinks the forecasting run.
# Default False; switch on without editing this file with:  TRTIM_DEBUG=1 python src/forecast.py
DEBUG = os.environ.get("TRTIM_DEBUG", "0") == "1"
DEBUG_N_CLIENTS = 2
DEBUG_N_ORIGINS = 2

# Debug runs write to their own sub-folder, so a debug working table can never be
# mistaken for (or resumed into) the full run.
RESULTS_DIR = OUTPUT_DIR / "debug" if DEBUG else OUTPUT_DIR
FORECASTS_FILE = RESULTS_DIR / "forecasts.parquet"  # the long-format working table
TIMING_FILE = RESULTS_DIR / "timing.json"           # how long forecasting / reconciliation took
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
