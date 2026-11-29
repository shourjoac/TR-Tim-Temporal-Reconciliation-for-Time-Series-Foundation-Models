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
# Default is the UCI electricity data; switch without editing this file with e.g.
#     TRTIM_DATASET=m_dense .venv/bin/python src/preprocess.py
# Valid names are the keys of DATASET_SETTINGS below.
DATASET = os.environ.get("TRTIM_DATASET", "uci_electricity")

# Project root folder = the folder that contains src/ (this file is src/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Everything that differs between datasets, in one table (DECISIONS.md D11-D13).
# All three datasets are held out from TimesFM-3's pretraining data, so the
# forecasts are zero-shot (D11). Each entry holds:
#   raw_file      where the downloaded file lives (under data/raw/, not committed to git)
#   data_start    first day used (history starts here)
#   data_end      last day used (inclusive)
#   first_origin  first test Monday; everything before it is always available as history
#   last_origin   last test Monday whose full week (Mon-Sun) is inside the data
#   unit          unit of the values after preprocessing (only used in table titles)
DATASET_SETTINGS = {
    # UCI ElectricityLoadDiagrams: 370 clients, 15-minute kW. 2 years history + 51 test weeks (D2, D3).
    "uci_electricity": {
        "raw_file": "LD2011_2014.txt",
        "data_start": "2012-01-01",    # drop 2011: many clients have placeholder zeros before they joined
        "data_end": "2014-12-31",      # the last day of the dataset
        "first_origin": "2014-01-06",  # first Monday of 2014
        "last_origin": "2014-12-22",
        "unit": "kWh",
    },
    # Madrid traffic flow: 30 sensors, hourly. 1 year history + 52 test weeks (D12).
    "m_dense": {
        "raw_file": "m_dense/M_DENSE_1H.parquet",
        "data_start": "2018-01-01",    # first day of the dataset (a Monday)
        "data_end": "2019-12-31",      # last day of the dataset
        "first_origin": "2018-12-31",  # the Monday after 52 full weeks of history
        "last_origin": "2019-12-23",
        "unit": "vehicles",
    },
    # ERCOT (Texas) load by weather zone: 8 zones, hourly. 2 years history + 52 test weeks (D13).
    "ercot": {
        "raw_file": "ercot/ercot_1H.parquet",
        "data_start": "2017-01-01",    # the file starts in 2004; we keep 3 years, like UCI
        "data_end": "2019-12-31",      # stop before COVID (2020) and the Feb 2021 winter storm
        "first_origin": "2018-12-31",
        "last_origin": "2019-12-23",
        "unit": "MWh",
    },
}
SETTINGS = DATASET_SETTINGS[DATASET]  # raises KeyError for an unknown TRTIM_DATASET

# The raw file of the chosen dataset. Not committed to git.
RAW_FILE = PROJECT_ROOT / "data" / "raw" / SETTINGS["raw_file"]

# Unit of the processed values, shown in the MAE table title.
UNIT = SETTINGS["unit"]

# Cleaned hourly / daily / weekly tables written by preprocess.py.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / DATASET

# Everything the experiments produce (working table, logs, tables, figures).
OUTPUT_DIR = PROJECT_ROOT / "outputs" / DATASET
# (The working table, timing, tables and figures live in RESULTS_DIR, defined under Debugging.)

# ---------------------------------------------------------------------------
# Data selection (DECISIONS.md D3, D1, D9)
# ---------------------------------------------------------------------------

DATA_START = SETTINGS["data_start"]  # first day used (see DATASET_SETTINGS)
DATA_END = SETTINGS["data_end"]      # inclusive: last day used

N_CLIENTS = None           # None = use ALL clients that pass the zero-day filter; an int samples that many
RANDOM_SEED = 42           # makes the client sampling reproducible (only used if N_CLIENTS is an int)

MAX_ZERO_DAY_FRACTION = 0.01  # drop clients where >1% of days have a zero total (after the DST fix)

# M_DENSE only (D12): drop sensors that repeat the same NON-ZERO value for this
# many hours in a row or more. Real traffic changes every hour, so such a
# stretch is a sensor outage that was filled in with the last reading.
MAX_FLAT_RUN_HOURS = 24

# ERCOT only (D13): hours (as stamped in the raw file, i.e. END of the hour)
# whose values are wrong in every zone and are replaced by interpolation.
# 2018-05-15 13:00: SOUTH_C jumps to 14,167 MW (neighbours about 7,900-8,900)
# while the other seven zones dip, and the total stays smooth.
ERCOT_BAD_HOURS = ["2018-05-15 13:00"]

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

# Test Mondays: one weekly forecast origin per Monday of the test year, each at Monday 00:00.
# UCI: 51 origins, 2014-01-06 (first Monday of 2014, so 2012-2013 is always available
# as history) to 2014-12-22 (last Monday whose full week Mon-Sun is inside the data).
# M_DENSE and ERCOT: 52 origins, 2018-12-31 to 2019-12-23.
TEST_ORIGINS = pd.date_range(SETTINGS["first_origin"], SETTINGS["last_origin"], freq="W-MON")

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
