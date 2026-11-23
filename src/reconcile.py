"""
reconcile.py - Make hourly, daily and weekly forecasts add up (temporal reconciliation).

Background:
    For one client and one forecast origin (a Monday) we have 176 base forecasts:
    168 hourly + 7 daily + 1 weekly. Because TimesFM forecasts each level
    separately, the 24 hourly forecasts of a day usually do not sum to that
    day's forecast. Reconciliation adjusts the 176 numbers so that they do
    ("coherent" forecasts), without re-running the model.

    All three methods below can be written as one recipe:
        1. pick 168 "bottom-level" hourly values b,
        2. rebuild all 176 numbers as S @ b, where S is the summing matrix.
    Because every daily/weekly value is then literally a sum of hours, the
    result is coherent by construction. The methods differ only in how b is chosen:
        bu  (bottom-up): b = the hourly base forecasts, unchanged.
        ols:             b = the least-squares fit to ALL 176 base forecasts,
                         every number weighted equally.
        wls (structural): like ols, but each number is weighted by 1 / (hours it covers),
                         so a weekly value (168 hours) is allowed to move more than an
                         hourly one. From Athanasopoulos et al. (2017),
                         "Forecasting with temporal hierarchies".

Reads:  nothing by itself (run_experiments.py passes in the working table).
Writes: nothing by itself.

How to use:
    from reconcile import reconcile_working_table
    extended = reconcile_working_table(forecasts)   # adds bu / ols / wls rows

Tests: tests/test_reconcile.py (run with `.venv/bin/python -m pytest tests`).
"""

import numpy as np
import pandas as pd

import config

# Order in which the levels are stacked into one vector: hours first, then days, then the week.
LEVEL_ORDER = ["hourly", "daily", "weekly"]

# Names of the reconciliation methods, as stored in the `method` column.
METHODS = ["bu", "ols", "wls"]


def build_summing_matrix(hours_per_day: int = config.HOURS_PER_DAY,
                         days_per_week: int = config.DAYS_PER_WEEK) -> np.ndarray:
    """
    Build the summing matrix S, which maps the hourly values of one week to all levels.

    Each row of S says which hours make up one number:
        rows 0..167   : identity  -> each hour is itself,
        rows 168..174 : one row per day, with 1s on that day's 24 hours,
        row 175       : all 1s    -> the week is the sum of all 168 hours.
    So for any vector of hourly values h (length 168), S @ h gives
    [the 168 hours, the 7 daily totals, the weekly total] (length 176).

    Args:
        hours_per_day: hours in one day (24). Smaller values are used in tests.
        days_per_week: days in one week (7).

    Returns:
        S, array of shape (n_hours + n_days + 1, n_hours), e.g. (176, 168).

    Example:
        >>> build_summing_matrix(2, 2)    # 2 days of 2 hours (values are floats; shown as ints here)
        array([[1, 0, 0, 0],    # hour 1
               [0, 1, 0, 0],    # hour 2
               [0, 0, 1, 0],    # hour 3
               [0, 0, 0, 1],    # hour 4
               [1, 1, 0, 0],    # day 1 = hours 1+2
               [0, 0, 1, 1],    # day 2 = hours 3+4
               [1, 1, 1, 1]])   # week  = all hours
    """
    n_hours = hours_per_day * days_per_week
    return np.vstack([
        np.eye(n_hours),                                             # each hour is itself
        np.kron(np.eye(days_per_week), np.ones((1, hours_per_day))),  # each day = sum of its hours
        np.ones((1, n_hours)),                                       # the week = sum of all hours
    ])


def structural_weights(S: np.ndarray) -> np.ndarray:
    """
    Return the structural WLS weight of each row: the number of hours it covers.

    Summing each row of S counts its 1s: 1 for an hour, 24 for a day, 168 for
    the week. Larger values have larger errors (in kWh), so they get a larger
    weight w, i.e. a smaller say (1/w) in the fit.

    Args:
        S: summing matrix, shape (176, 168).

    Returns:
        Vector w of length 176: [1]*168 + [24]*7 + [168].
    """
    return S.sum(axis=1)


def reconciliation_matrix(S: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Return the matrix P that turns base forecasts into reconciled forecasts: y_rec = P @ y_hat.

    P = S (S' W^-1 S)^-1 S' W^-1  with W^-1 = diag(1 / weights).
    This is the weighted least-squares fit of hourly values b to all 176
    forecasts (b = (S' W^-1 S)^-1 S' W^-1 y_hat), followed by S @ b to rebuild every level.
    With all weights equal to 1 it is the OLS method.

    Computing P once and reusing it for every client and origin is much faster
    than solving the same small system thousands of times.

    Args:
        S: summing matrix, shape (176, 168).
        weights: one positive weight per row of S, length 176.

    Returns:
        P, shape (176, 176).
    """
    W_inv = np.diag(1.0 / weights)
    # np.linalg.solve(A, B) computes A^-1 @ B without forming the inverse explicitly (more accurate).
    G = np.linalg.solve(S.T @ W_inv @ S, S.T @ W_inv)  # shape (168, 176): base forecasts -> hourly values
    return S @ G


def reconcile_bu(y_hat: np.ndarray, S: np.ndarray) -> np.ndarray:
    """
    Bottom-up: keep the hourly forecasts and recompute days and the week as their sums.

    Args:
        y_hat: base forecasts, shape (176,) or (n, 176) for n stacked vectors.
        S: summing matrix, shape (176, 168).

    Returns:
        Coherent forecasts, same shape as y_hat.
    """
    n_hours = S.shape[1]
    hourly = y_hat[..., :n_hours]  # the first 168 entries are the hourly forecasts
    return hourly @ S.T            # same as S @ hourly for each vector


def reconcile_ols(y_hat: np.ndarray, S: np.ndarray) -> np.ndarray:
    """
    OLS: the smallest equal-weight adjustment of all 176 forecasts that makes them coherent.

    y_rec = S @ solve(S'S, S' y_hat).

    Args:
        y_hat: base forecasts, shape (176,) or (n, 176).
        S: summing matrix, shape (176, 168).

    Returns:
        Coherent forecasts, same shape as y_hat.
    """
    P = reconciliation_matrix(S, np.ones(S.shape[0]))
    return y_hat @ P.T


def reconcile_wls(y_hat: np.ndarray, S: np.ndarray) -> np.ndarray:
    """
    Structural WLS: like OLS, but each number is weighted by 1 / (hours it covers).

    y_rec = S @ solve(S' W^-1 S, S' W^-1 y_hat), W = diag([1]*168 + [24]*7 + [168]).

    Args:
        y_hat: base forecasts, shape (176,) or (n, 176).
        S: summing matrix, shape (176, 168).

    Returns:
        Coherent forecasts, same shape as y_hat.
    """
    P = reconciliation_matrix(S, structural_weights(S))
    return y_hat @ P.T


def reconcile_working_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """
    Apply bu, ols and wls to every (client, origin) in the working table and append the results.

    For each client and origin, the 176 `base` rows are stacked in the order
    hourly steps 1..168, daily steps 1..7, weekly step 1, reconciled, and
    written back as new rows with method = "bu" / "ols" / "wls". All other
    columns (client, origin, level, step, target_time, y_true) are copied.
    The model is never re-run. (run_experiments.py times this function.)

    Args:
        forecasts: long-format working table with columns
            client, origin, level, step, target_time, y_true, method, y_hat.
            Must contain all 176 base rows for every (client, origin).

    Returns:
        The input rows (minus any old bu/ols/wls rows) plus 3 x (number of base rows) new rows.
    """
    S = build_summing_matrix()
    n_per_group = S.shape[0]  # 176 numbers per (client, origin)

    base = forecasts[forecasts["method"] == "base"].copy()
    # Sort so that each consecutive block of 176 rows is one (client, origin) in the stacking order.
    base["level_rank"] = base["level"].map({level: i for i, level in enumerate(LEVEL_ORDER)})
    base = base.sort_values(["client", "origin", "level_rank", "step"]).drop(columns="level_rank")
    group_sizes = base.groupby(["client", "origin"]).size()
    assert (group_sizes == n_per_group).all(), f"every (client, origin) needs {n_per_group} base forecasts"

    # One row per (client, origin), 176 columns: shape (n_groups, 176).
    y_hat = base["y_hat"].to_numpy().reshape(-1, n_per_group)

    reconcilers = {"bu": reconcile_bu, "ols": reconcile_ols, "wls": reconcile_wls}
    new_tables = []
    for method, reconcile in reconcilers.items():
        rows = base.copy()
        rows["method"] = method
        rows["y_hat"] = reconcile(y_hat, S).reshape(-1)  # back to one value per row, same order
        new_tables.append(rows)

    keep = forecasts[~forecasts["method"].isin(METHODS)]  # so running twice does not duplicate rows
    return pd.concat([keep, *new_tables], ignore_index=True)


def count_negative(forecasts: pd.DataFrame) -> pd.Series:
    """
    Count forecasts below zero for each method (we report them instead of clipping).

    Electricity use cannot be negative, but OLS/WLS can push small values below
    zero when they spread a large daily/weekly adjustment over the hours.
    Clipping would break coherence again, so we only count them.

    Args:
        forecasts: working table with columns method, y_hat.

    Returns:
        Series indexed by method with the number of negative y_hat values.
    """
    return (forecasts["y_hat"] < 0).groupby(forecasts["method"]).sum().astype(int)
