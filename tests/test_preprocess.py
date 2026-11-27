"""
test_preprocess.py - Checks for the dataset-specific cleaning helpers in preprocess.py.

What it does:
    Runs the M_DENSE and ERCOT helpers on tiny hand-made data, so the tests
    need no downloaded files and finish in a second.

Reads:  nothing.
Writes: nothing (temporary files only).

How to run (from the project root):
    .venv/bin/python -m pytest tests -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The code lives in src/; add it to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from preprocess import load_ercot_raw, longest_nonzero_flat_run, to_daily, to_weekly


def test_flat_run_counts_only_nonzero_repeats():
    """A run of zeros (quiet night) must not count; a run of equal non-zero values must."""
    series = pd.Series([5, 7, 7, 7, 0, 0, 0, 0, 3])
    assert longest_nonzero_flat_run(series) == 3


def test_flat_run_of_changing_series_is_one():
    """Values that change every step have runs of length 1; an all-zero series has none."""
    assert longest_nonzero_flat_run(pd.Series([1.0, 2.0, 3.0, 2.0])) == 1
    assert longest_nonzero_flat_run(pd.Series([0.0, 0.0, 0.0])) == 0


def write_fev_file(path: Path, index: pd.DatetimeIndex, values: np.ndarray) -> None:
    """Save one series in the layout of autogluon/fev_datasets (one row per series)."""
    pd.DataFrame({"id": ["ZONE"], "timestamp": [list(index)], "target": [list(values)]}).to_parquet(path)


def test_ercot_loader_shifts_stamps_and_fills_gaps(tmp_path):
    """
    End-stamped input 2018-12-31 01:00 .. 2019-01-15 00:00 must come back
    start-stamped (2018-12-31 00:00 .. 2019-01-14 23:00) with the empty hour filled.
    """
    end_stamps = pd.date_range("2018-12-31 01:00", "2019-01-15 00:00", freq="h")
    values = np.arange(len(end_stamps), dtype=float)  # a straight line: interpolation is exact
    values[30] = np.nan                               # one empty hour, like a spring DST hour
    path = tmp_path / "ercot_1H.parquet"
    write_fev_file(path, end_stamps, values)

    hourly = load_ercot_raw(path, "2018-12-31", "2019-01-14")

    assert hourly.index[0] == pd.Timestamp("2018-12-31 00:00")
    assert hourly.index[-1] == pd.Timestamp("2019-01-14 23:00")
    assert not hourly.isna().any().any()
    np.testing.assert_allclose(hourly["ZONE"].to_numpy(), np.arange(len(end_stamps)))

    # Two complete Monday-to-Sunday weeks, each the sum of its 168 hours.
    weekly = to_weekly(to_daily(hourly))
    assert list(weekly.index) == [pd.Timestamp("2018-12-31"), pd.Timestamp("2019-01-07")]
    assert weekly["ZONE"].iloc[0] == np.arange(config.HOURS_PER_WEEK).sum()
