"""
metrics.py - Measure incoherence (gap %) and accuracy (MAE, MASE) of the forecasts.

Metrics:
    Gap %  - how badly forecasts at two levels disagree. Uses forecasts only, not actual values.
               hourly -> daily : |sum of a day's 24 hourly forecasts - daily forecast| / daily forecast x 100
               hourly -> weekly: |sum of 168 hourly forecasts - weekly forecast| / weekly forecast x 100
               daily  -> weekly: |sum of 7 daily forecasts  - weekly forecast| / weekly forecast x 100
             Coherent (reconciled) forecasts have a gap of 0.
    MAE    - mean absolute error |y_hat - y_true| in the dataset's unit (config.UNIT, e.g. kWh), per level and method.
    MASE   - MAE divided by the MAE of a "same time last week" (seasonal naive) forecast
             on the training data. MASE < 1 means better than that simple baseline. Because it
             is scale-free, clients of very different sizes can be averaged fairly.

Reads:  nothing by itself (run_experiments.py passes in the data).
Writes: nothing by itself.

How to use:
    from metrics import gap_percent, mae_table, mase_table
"""

import numpy as np
import pandas as pd

import config

LEVEL_ORDER = ["hourly", "daily", "weekly"]
METHOD_ORDER = ["base", "bu", "ols", "wls"]


def stack_forecasts(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Turn the long table into one row of 176 numbers per (method, client, origin).

    The 176 columns are ordered hourly steps 1..168, daily 1..7, weekly 1
    (the same order as in reconcile.py).

    Args:
        forecasts: working table with columns method, client, origin, level, step, y_hat.

    Returns:
        (keys, values): keys is a DataFrame with columns method, client, origin
        (one row per group); values is an array of shape (n_groups, 176).
    """
    n_per_group = config.HOURS_PER_WEEK + config.DAYS_PER_WEEK + 1
    ordered = forecasts.assign(level_rank=forecasts["level"].map({lv: i for i, lv in enumerate(LEVEL_ORDER)}))
    ordered = ordered.sort_values(["method", "client", "origin", "level_rank", "step"])
    values = ordered["y_hat"].to_numpy().reshape(-1, n_per_group)
    keys = ordered[["method", "client", "origin"]].iloc[::n_per_group].reset_index(drop=True)
    return keys, values


def gap_percent(forecasts: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the gap % between levels for every method, client, origin (and day, for hourly->daily).

    Args:
        forecasts: working table (any methods).

    Returns:
        Long DataFrame with columns method, client, origin, pair, period, gap_pct.
        `pair` is "hourly->daily", "hourly->weekly" or "daily->weekly";
        `period` is the day number 1..7 for hourly->daily and 1 otherwise.
        gap_pct is NaN where the coarser forecast is 0 (division by zero).
    """
    keys, values = stack_forecasts(forecasts)
    hpd, dpw, hpw = config.HOURS_PER_DAY, config.DAYS_PER_WEEK, config.HOURS_PER_WEEK
    hourly = values[:, :hpw]
    daily = values[:, hpw:hpw + dpw]
    weekly = values[:, -1:]

    # Sum the 24 hourly forecasts of each day: reshape (n, 168) -> (n, 7, 24) and sum the hours.
    hourly_per_day = hourly.reshape(-1, dpw, hpd).sum(axis=2)
    comparisons = {
        "hourly->daily": (hourly_per_day, daily),                      # 7 gaps per group
        "hourly->weekly": (hourly.sum(axis=1, keepdims=True), weekly),  # 1 gap per group
        "daily->weekly": (daily.sum(axis=1, keepdims=True), weekly),    # 1 gap per group
    }

    parts = []
    for pair, (summed, coarse) in comparisons.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.abs(summed - coarse) / np.abs(coarse) * 100
        gap[coarse == 0] = np.nan  # a zero forecast at the coarse level gives an undefined percentage
        n_periods = gap.shape[1]
        parts.append(pd.DataFrame({
            "method": np.repeat(keys["method"].to_numpy(), n_periods),
            "client": np.repeat(keys["client"].to_numpy(), n_periods),
            "origin": np.repeat(keys["origin"].to_numpy(), n_periods),
            "pair": pair,
            "period": np.tile(np.arange(1, n_periods + 1), len(keys)),
            "gap_pct": gap.reshape(-1),
        }))
    return pd.concat(parts, ignore_index=True)


def gap_summary(gaps: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise gap % as mean / median / max per method and level pair.

    Args:
        gaps: output of gap_percent().

    Returns:
        DataFrame indexed by (method, pair) with columns mean, median, max, n_undefined.
    """
    grouped = gaps.groupby(["method", "pair"], sort=False)["gap_pct"]
    summary = grouped.agg(["mean", "median", "max"])
    summary["n_undefined"] = grouped.apply(lambda s: int(s.isna().sum()))
    return summary


def mae_per_client(forecasts: pd.DataFrame) -> pd.DataFrame:
    """
    MAE for every client, level and method (averaged over all origins and steps).

    Args:
        forecasts: working table.

    Returns:
        DataFrame with columns client, level, method, mae.
    """
    errors = forecasts.assign(abs_error=(forecasts["y_hat"] - forecasts["y_true"]).abs())
    return errors.groupby(["client", "level", "method"], as_index=False)["abs_error"].mean().rename(
        columns={"abs_error": "mae"})


def mae_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """
    Table A (MAE): mean absolute error per level (rows) and method (columns), in the dataset's unit (config.UNIT).

    Every forecast counts equally, so large clients dominate the MAE; use MASE
    for a size-independent comparison.

    Args:
        forecasts: working table.

    Returns:
        DataFrame, index = level, columns = method.
    """
    abs_error = (forecasts["y_hat"] - forecasts["y_true"]).abs()
    table = abs_error.groupby([forecasts["level"], forecasts["method"]]).mean().unstack("method")
    return order_table(table)


def seasonal_naive_scale(tables: dict[str, pd.DataFrame], first_origin: pd.Timestamp) -> pd.DataFrame:
    """
    MASE scale: MAE of the seasonal naive forecast on data before the first test origin.

    The seasonal naive forecast predicts each value with the value one season
    earlier (SEASONAL_PERIOD: 168 hours, 7 days or 1 week ago, i.e. "same time
    last week"). Only training data (before the first origin) is used, so no
    test information leaks into the scale.

    Args:
        tables: dict level -> processed table (index = period start, columns = clients).
        first_origin: the first test origin; data from here on is excluded.

    Returns:
        DataFrame, index = client, columns = level, values = naive MAE (config.UNIT).
    """
    scales = {}
    for level, table in tables.items():
        train = table.loc[table.index < first_origin]
        # diff(m) = y_t - y_{t-m}: the error of predicting y_t with the value m steps earlier.
        naive_errors = train.diff(config.SEASONAL_PERIOD[level]).abs()
        scales[level] = naive_errors.mean()  # NaNs from the first m rows are skipped
    return pd.DataFrame(scales)


def mase_per_client(client_mae: pd.DataFrame, scale: pd.DataFrame) -> pd.DataFrame:
    """
    MASE for every client, level and method: that client's MAE divided by its naive scale.

    Args:
        client_mae: output of mae_per_client().
        scale: output of seasonal_naive_scale().

    Returns:
        client_mae with an extra column `mase`.
    """
    # Reshape the (client x level) scale table into rows of (client, level, scale) for merging.
    scale_long = scale.stack().reset_index()
    scale_long.columns = ["client", "level", "scale"]
    merged = client_mae.merge(scale_long, on=["client", "level"], how="left")
    merged["mase"] = merged["mae"] / merged["scale"]
    return merged.drop(columns="scale")


def mase_table(client_errors: pd.DataFrame) -> pd.DataFrame:
    """
    Table A (MASE): average over clients of each client's MASE, per level and method.

    Args:
        client_errors: output of mase_per_client().

    Returns:
        DataFrame, index = level, columns = method.
    """
    table = client_errors.groupby(["level", "method"])["mase"].mean().unstack("method")
    return order_table(table)


def order_table(table: pd.DataFrame) -> pd.DataFrame:
    """Sort rows as hourly/daily/weekly and columns as base/bu/ols/wls (keeping only those present)."""
    rows = [level for level in LEVEL_ORDER if level in table.index]
    columns = [method for method in METHOD_ORDER if method in table.columns]
    return table.loc[rows, columns]
