"""
preprocess.py - Turn a raw dataset file into clean hourly, daily and weekly
tables, and log every cleaning step.

What it does for the UCI electricity data (in order):
    1. Load the raw 15-minute file (kW).
    2. Keep only DATA_START..DATA_END.
    3. Fix the daylight-saving-time (DST) days.
    4. Convert kW to kWh (divide by 4) and sum the quarter-hours into hours.
    5. Drop clients with too many zero days (and optionally sample N_CLIENTS).
    6. Sum the hours up to daily and weekly totals.
    7. Check that the three tables add up exactly (coherence).
    8. Save the tables and the preprocessing log.

M_DENSE (Madrid traffic) and ERCOT (Texas load) are already hourly, so their
loaders replace steps 1-4 with their own cleaning (see load_m_dense_raw and
load_ercot_raw); steps 5-8 are the same for every dataset.

Only the load_<dataset>_raw() functions know anything about a file format.
Each returns an HOURLY table (index = start of the hour, one column per
series, in a unit that can be summed); every later step is generic
(DECISIONS.md D7).

Reads (the one that matches config.DATASET):
    data/raw/LD2011_2014.txt              (uci_electricity)
    data/raw/m_dense/M_DENSE_1H.parquet   (m_dense)
    data/raw/ercot/ercot_1H.parquet       (ercot)
Writes:
    data/processed/<DATASET>/hourly.parquet, daily.parquet, weekly.parquet
        (index = start of the period, columns = client IDs, values = kWh)
    outputs/<DATASET>/preprocessing_log.json   (machine-readable log)
    outputs/<DATASET>/preprocessing_log.md     (human-readable log)

How to run (from the project root, takes about a minute):
    .venv/bin/python src/preprocess.py                          # UCI (the default)
    TRTIM_DATASET=m_dense .venv/bin/python src/preprocess.py
    TRTIM_DATASET=ercot   .venv/bin/python src/preprocess.py
"""

import json

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# Preprocessing log
# ---------------------------------------------------------------------------

# Every step appends one entry here; the list is saved as JSON and Markdown at
# the end so the report can quote exactly what was done and why.
LOG: list[dict] = []


def record(step: str, why: str, **details) -> None:
    """
    Append one entry to the preprocessing log and print a short summary.

    Args:
        step: short name of the step, e.g. "filter_dates".
        why: one report-ready sentence explaining why the step is needed.
        **details: any facts about the step's effect (row counts, client IDs, dates...).
            Values must be JSON-serialisable (str, int, float, list, dict).

    Example:
        record("convert_units", "Energy can be summed over time; power cannot.", factor=0.25)
    """
    LOG.append({"step": step, "why": why, **details})
    print(f"[{step}] " + ", ".join(f"{k}={v}" for k, v in details.items() if not isinstance(v, (list, dict))))


def save_log(output_dir) -> None:
    """
    Save LOG as preprocessing_log.json and a readable preprocessing_log.md.

    Args:
        output_dir: pathlib.Path of the folder to write into (created if missing).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "preprocessing_log.json", "w") as f:
        json.dump(LOG, f, indent=2)

    lines = ["# Preprocessing log", "", f"Dataset: `{config.DATASET}`", ""]
    for number, entry in enumerate(LOG, start=1):
        lines.append(f"## {number}. {entry['step']}")
        lines.append("")
        lines.append(f"**Why:** {entry['why']}")
        lines.append("")
        for key, value in entry.items():
            if key in ("step", "why"):
                continue
            # Long lists (e.g. client IDs) are written on one line so the file stays readable.
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value) if value else "(none)"
            lines.append(f"- **{key}:** {value}")
        lines.append("")
    (output_dir / "preprocessing_log.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Step 1: load the raw file (UCI-specific)
# ---------------------------------------------------------------------------

def read_uci_file(path) -> pd.DataFrame:
    """
    Read the raw UCI file into a DataFrame of 15-minute power readings (kW).

    Args:
        path: path to LD2011_2014.txt.

    Returns:
        DataFrame with a DatetimeIndex (one row per 15 minutes) and one float
        column per client (MT_001 ... MT_370). Values are kW.

    Notes on the file format (verified by inspection, see DECISIONS.md):
        - columns are separated by ";" and decimals use a comma ("2,53"),
        - the first column has an empty name and holds the timestamp,
        - each timestamp marks the END of its 15-minute interval: the first
          row is 2011-01-01 00:15 and the last is 2015-01-01 00:00.
    """
    raw = pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)
    raw.index.name = "timestamp"
    return raw


def end_stamp_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Return the calendar day each END-stamped 15-minute reading belongs to.

    A reading stamped 2012-01-02 00:00 covers 23:45-24:00 on 2012-01-01, so we
    step back one minute before taking the date.

    Args:
        index: DatetimeIndex of end-stamped readings.

    Returns:
        DatetimeIndex (same length) of midnights, one per reading.
    """
    return (index - pd.Timedelta(minutes=1)).normalize()


# ---------------------------------------------------------------------------
# Step 2: keep the chosen date range (generic)
# ---------------------------------------------------------------------------

def filter_dates(readings: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """
    Keep the readings that belong to the days start..end (both inclusive).

    Because timestamps mark the end of each interval, day `start` begins with
    the row stamped start 00:15 and day `end` finishes with the row stamped
    (end + 1 day) 00:00. So we keep start 00:00 < timestamp <= end+1 00:00.

    Args:
        readings: 15-minute DataFrame with an end-stamped DatetimeIndex.
        start, end: dates as "YYYY-MM-DD" strings.

    Returns:
        The filtered DataFrame.
    """
    first = pd.Timestamp(start)
    last = pd.Timestamp(end) + pd.Timedelta(days=1)
    return readings.loc[(readings.index > first) & (readings.index <= last)]


# ---------------------------------------------------------------------------
# Step 3: daylight-saving-time fixes (UCI-specific, DECISIONS.md D8)
# ---------------------------------------------------------------------------

# On DST days the problem readings are the four rows stamped 01:00-01:45.
# (Found by inspecting the file; this is one row earlier than the end-stamp
# convention would suggest, so we use what the data shows.)
DST_ROW_TIMES = ["01:00", "01:15", "01:30", "01:45"]


def dst_rows(readings: pd.DataFrame, day: pd.Timestamp) -> pd.Index:
    """
    Return the timestamps of the four DST-affected rows on one day.

    Args:
        readings: 15-minute DataFrame.
        day: the DST day (midnight timestamp).

    Returns:
        Index of the timestamps day 01:00, 01:15, 01:30, 01:45.
    """
    return pd.Index([day + pd.Timedelta(t + ":00") for t in DST_ROW_TIMES])


def find_march_dst_days(readings: pd.DataFrame) -> list[pd.Timestamp]:
    """
    Find the spring DST days: days where most clients read exactly 0 in the
    01:00-01:45 rows while reading > 0 just before and after.

    In Portugal the clocks jump from 01:00 to 02:00 on the last Sunday of
    March, so that hour never happens and the file stores zeros instead.

    Args:
        readings: 15-minute DataFrame (kW).

    Returns:
        Sorted list of midnight timestamps, one per DST day found.
    """
    found = []
    # Only Sundays in March can be spring DST days, so we only check those.
    days = pd.Series(end_stamp_day(readings.index)).unique()
    for day in pd.DatetimeIndex(days):
        if day.month != 3 or day.dayofweek != 6:
            continue
        rows = dst_rows(readings, day)
        before = readings.loc[day + pd.Timedelta("00:45:00")]
        after = readings.loc[day + pd.Timedelta("02:00:00")]
        active = (before > 0) & (after > 0)  # clients that are clearly consuming around 1-2 am
        zeroed = (readings.loc[rows] == 0).all() & active
        # "Most" = more than half of the active clients are zeroed in all four rows.
        if active.sum() > 0 and zeroed.sum() / active.sum() > 0.5:
            found.append(day)
    return found


def find_october_dst_days(readings: pd.DataFrame) -> list[pd.Timestamp]:
    """
    Return the autumn DST days: the last Sunday of October of every year in the data.

    On that day the clocks go back from 02:00 to 01:00, so the hour 1-2 am
    happens twice and the file stores both hours' consumption in one hour.

    Args:
        readings: 15-minute DataFrame.

    Returns:
        List of midnight timestamps (one per October in the data).
    """
    days = []
    for year in sorted(set(readings.index.year)):
        october_31 = pd.Timestamp(year=year, month=10, day=31)
        # Step back from 31 October to the nearest Sunday (dayofweek 6).
        last_sunday = october_31 - pd.Timedelta(days=(october_31.dayofweek - 6) % 7)
        if last_sunday + pd.Timedelta("01:45:00") in readings.index:
            days.append(last_sunday)
    return days


def neighbour_ratio(readings: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """
    Per client: mean of the DST rows divided by the mean of the hours either side.

    Used only to describe the DST effect in the log: about 0 means zeroed,
    about 2 means doubled, about 1 means unaffected.

    Args:
        readings: 15-minute DataFrame.
        day: DST day (midnight timestamp).

    Returns:
        Series indexed by client (NaN where the neighbours are zero).
    """
    hit = readings.loc[dst_rows(readings, day)].mean()
    neighbours = pd.concat([
        readings.loc[day + pd.Timedelta("00:00:00"): day + pd.Timedelta("00:45:00")],
        readings.loc[day + pd.Timedelta("02:00:00"): day + pd.Timedelta("02:45:00")],
    ]).mean()
    return hit / neighbours.replace(0, np.nan)


def fix_march_dst(readings: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    """
    Replace the zeros in the DST rows of spring DST days by linear interpolation.

    Only values that are exactly 0 are replaced, so clients whose meters were
    not affected keep their real readings (DECISIONS.md D8).

    Args:
        readings: 15-minute DataFrame (kW).
        days: spring DST days from find_march_dst_days().

    Returns:
        A fixed copy of `readings`.
    """
    fixed = readings.copy()
    for day in days:
        rows = dst_rows(fixed, day)
        block = fixed.loc[rows]
        # Mark the zeros as missing (NaN) so interpolate() fills them...
        fixed.loc[rows] = block.mask(block == 0)
    # ...then draw a straight line between the readings just before and after.
    # limit_area="inside" means we only fill gaps that have real values on both sides.
    fixed = fixed.interpolate(method="linear", limit_area="inside")
    return fixed


def fix_october_dst(readings: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    """
    Halve the DST rows on autumn DST days, which contain two hours' consumption.

    Applied to all clients, as described in the UCI documentation (DECISIONS.md D8).

    Args:
        readings: 15-minute DataFrame (kW).
        days: autumn DST days from find_october_dst_days().

    Returns:
        A fixed copy of `readings`.
    """
    fixed = readings.copy()
    for day in days:
        rows = dst_rows(fixed, day)
        fixed.loc[rows] = fixed.loc[rows] / 2
    return fixed


def load_uci_raw(path, start: str, end: str) -> pd.DataFrame:
    """
    Load the UCI file and return clean 15-minute ENERGY readings (kWh).

    This is the only dataset-specific function (DECISIONS.md D7): to add a new
    dataset, write a load_<name>_raw() that returns the same kind of table.
    It covers steps 1-4: load, keep the date range, fix DST, convert to kWh.

    Args:
        path: path to LD2011_2014.txt.
        start, end: first and last day to keep ("YYYY-MM-DD", inclusive).

    Returns:
        DataFrame, end-stamped 15-minute DatetimeIndex, one column per client, kWh.
    """
    # --- Step 1: load -------------------------------------------------------
    raw = read_uci_file(path)
    readings_per_day = pd.Series(end_stamp_day(raw.index)).value_counts()
    record(
        "load_raw",
        "The raw file holds 15-minute average power (kW) for 370 clients; we verified its format before use.",
        file=str(path.name),
        rows=len(raw),
        clients=raw.shape[1],
        first_timestamp=str(raw.index[0]),
        last_timestamp=str(raw.index[-1]),
        separator=";",
        decimal_separator=",",
        timestamp_convention="end of 15-minute interval (first row 00:15, last row midnight)",
        readings_per_day_all_96=bool((readings_per_day == 96).all()),
        any_missing_values=bool(raw.isna().any().any()),
    )

    # --- Step 2: keep the chosen date range ---------------------------------
    rows_before = len(raw)
    readings = filter_dates(raw, start, end)
    record(
        "filter_dates",
        "2011 is dropped because many clients only joined during 2011 and show placeholder zeros before that.",
        start=start,
        end=end,
        rows_before=rows_before,
        rows_after=len(readings),
        first_timestamp=str(readings.index[0]),
        last_timestamp=str(readings.index[-1]),
    )

    # --- Step 3: daylight saving time ---------------------------------------
    march_days = find_march_dst_days(readings)
    # Count how many values (client x row) are exactly zero and will be interpolated, per day.
    zero_counts = {str(d.date()): int((readings.loc[dst_rows(readings, d)] == 0).sum().sum()) for d in march_days}
    readings = fix_march_dst(readings, march_days)
    record(
        "fix_dst_march",
        "On the spring DST day the clock skips 1-2 am, so the file stores zeros; we replace those zeros by linear interpolation from the neighbouring readings.",
        affected_row_times=DST_ROW_TIMES,
        days_fixed=[str(d.date()) for d in march_days],
        zero_values_replaced_per_day=zero_counts,
        rule="only exact zeros are replaced; clients whose meters were not zeroed are left unchanged",
    )

    october_days = find_october_dst_days(readings)
    # Median ratio over clients ~2 confirms the hour really holds two hours' worth.
    ratios = {str(d.date()): round(float(neighbour_ratio(readings, d).median()), 2) for d in october_days}
    readings = fix_october_dst(readings, october_days)
    record(
        "fix_dst_october",
        "On the autumn DST day the hour 1-2 am happens twice and the file stores both hours in one, so we halve those readings.",
        affected_row_times=DST_ROW_TIMES,
        days_fixed=[str(d.date()) for d in october_days],
        median_ratio_to_neighbouring_hours_before_fix=ratios,
        rule="all clients are halved, as described in the UCI documentation",
    )

    # --- Step 4: kW -> kWh ----------------------------------------------------
    # Each value is the AVERAGE power (kW) over 15 minutes. Energy = power x time,
    # and 15 minutes = 1/4 hour, so energy (kWh) = kW / 4. We need energy because
    # energy adds up over time (4 quarter-hours make an hour); average power does not.
    readings = readings / config.READINGS_PER_HOUR
    record(
        "convert_kw_to_kwh",
        "Values are average power over 15 minutes; dividing by 4 gives energy (kWh), which can be summed over time.",
        divided_by=config.READINGS_PER_HOUR,
    )
    return readings


# ---------------------------------------------------------------------------
# Loaders for datasets that are already hourly (M_DENSE, ERCOT)
# ---------------------------------------------------------------------------

def read_fev_parquet(path) -> pd.DataFrame:
    """
    Read a dataset file from the Hugging Face collection autogluon/fev_datasets.

    Those files store ONE ROW PER SERIES, with three columns: `id` (series
    name), `timestamp` (list of times) and `target` (list of values). We turn
    that into our usual wide table: one row per time, one column per series.

    Args:
        path: path to the .parquet file.

    Returns:
        DataFrame with a DatetimeIndex and one float column per series
        (NaN where a series has no value at that time).
    """
    stored = pd.read_parquet(path)
    columns = {
        str(row.id): pd.Series(np.asarray(row.target, dtype=float), index=pd.DatetimeIndex(row.timestamp))
        for row in stored.itertuples()
    }
    table = pd.DataFrame(columns)
    table.index.name = "timestamp"
    return table


def longest_nonzero_flat_run(series: pd.Series) -> int:
    """
    Length of the longest stretch in which a series repeats the same NON-ZERO value.

    Used to find sensors whose outages were filled in with the last reading:
    real traffic changes every hour, so e.g. 265 identical hours in a row
    cannot be measurements. Runs of zeros are ignored, because zero traffic
    at night is plausible.

    Args:
        series: one series of values.

    Returns:
        Number of consecutive identical non-zero values in the longest such run (0 if none).

    Example:
        >>> longest_nonzero_flat_run(pd.Series([5, 7, 7, 7, 0, 0, 0, 0, 3]))
        3
    """
    # A new run starts wherever the value differs from the previous one;
    # cumsum() then gives every run its own number.
    run_id = (series != series.shift()).cumsum()
    run_lengths = series[series != 0].groupby(run_id).size()
    return int(run_lengths.max()) if len(run_lengths) else 0


def load_m_dense_raw(path, start: str, end: str) -> pd.DataFrame:
    """
    Load the M_DENSE (Madrid traffic) file and return clean hourly vehicle counts.

    The file is already hourly, start-stamped, with no missing values and no
    DST problem, so the only cleaning is to drop sensors with filled-in outages
    (DECISIONS.md D12).

    Unit: each value is a traffic intensity in vehicles per hour (the mean of
    the 15-minute readings in that hour). Over one hour that equals the number
    of vehicles, so hourly values can be summed into daily and weekly counts.

    Args:
        path: path to M_DENSE_1H.parquet.
        start, end: first and last day to keep ("YYYY-MM-DD", inclusive).

    Returns:
        DataFrame, start-stamped hourly DatetimeIndex, one column per sensor, vehicles.
    """
    raw = read_fev_parquet(path)
    record(
        "load_raw",
        "The raw file holds hourly traffic intensity (vehicles per hour) for 30 sensors in Madrid; we verified its format before use.",
        file=str(path.name),
        rows=len(raw),
        sensors=raw.shape[1],
        first_timestamp=str(raw.index[0]),
        last_timestamp=str(raw.index[-1]),
        timestamp_convention="start of each hour",
        all_steps_one_hour=bool((raw.index[1:] - raw.index[:-1] == pd.Timedelta(hours=1)).all()),
        any_missing_values=bool(raw.isna().any().any()),
        any_negative_values=bool((raw < 0).any().any()),
    )

    rows_before = len(raw)
    # Start-stamped hours: day `end` finishes with the row stamped end 23:00.
    hourly = raw.loc[start: pd.Timestamp(end) + pd.Timedelta(hours=config.HOURS_PER_DAY - 1)]
    record(
        "filter_dates",
        "The whole file is used: 2018 is the history and 2019 the test year.",
        start=start,
        end=end,
        rows_before=rows_before,
        rows_after=len(hourly),
    )

    flat_runs = hourly.apply(longest_nonzero_flat_run)
    dropped = sorted(flat_runs[flat_runs >= config.MAX_FLAT_RUN_HOURS].index, key=int)
    kept = hourly.drop(columns=dropped)
    record(
        "drop_flat_sensors",
        "Sensors that repeat the same non-zero value for 24 hours or more are dropped: real traffic changes every hour, so these stretches are outages filled in with the last reading, not measurements.",
        max_flat_run_hours=config.MAX_FLAT_RUN_HOURS,
        sensors_before=hourly.shape[1],
        sensors_after=kept.shape[1],
        dropped_sensors=dropped,
        longest_flat_run_of_dropped_sensors={sensor: int(flat_runs[sensor]) for sensor in dropped},
        longest_flat_run_among_kept_sensors=int(flat_runs.drop(dropped).max()),
        mean_vehicles_per_hour_dropped=round(float(hourly[dropped].mean().mean()), 1),
        mean_vehicles_per_hour_kept=round(float(kept.mean().mean()), 1),
    )
    return kept


def load_ercot_raw(path, start: str, end: str) -> pd.DataFrame:
    """
    Load the ERCOT (Texas) load file and return clean hourly energy per weather zone.

    Cleaning steps (DECISIONS.md D13):
        1. The file stamps each value with the END of its hour (the first row
           is 01:00), so we move every stamp back one hour to the START.
        2. Keep only start..end.
        3. Known bad hours (config.ERCOT_BAD_HOURS) are blanked in every zone.
        4. Blank hours are filled by linear interpolation. Apart from step 3
           these are the spring DST hours: when the clocks jump forward, one
           hour per year does not exist and the file leaves it empty.
           (The autumn DST hour is already a normal single value in the file.)

    Unit: values are the average load in MW over the hour, which is the same
    number as the energy in MWh for that hour, so hours can be summed.

    Args:
        path: path to ercot_1H.parquet.
        start, end: first and last day to keep ("YYYY-MM-DD", inclusive).

    Returns:
        DataFrame, start-stamped hourly DatetimeIndex, one column per zone, MWh.
    """
    raw = read_fev_parquet(path)
    record(
        "load_raw",
        "The raw file holds hourly average load (MW) for the 8 ERCOT weather zones; we verified its format before use.",
        file=str(path.name),
        rows=len(raw),
        zones=list(raw.columns),
        first_timestamp=str(raw.index[0]),
        last_timestamp=str(raw.index[-1]),
        timestamp_convention="end of each hour (first row 01:00, last row midnight)",
        all_steps_one_hour=bool((raw.index[1:] - raw.index[:-1] == pd.Timedelta(hours=1)).all()),
        missing_values_per_zone=int(raw.isna().sum().max()),
        any_zero_or_negative_values=bool((raw <= 0).any().any()),
    )

    # Step 3 first, while the stamps still match the raw file (and config.ERCOT_BAD_HOURS).
    # intersection(): ignore listed hours that are not in this file (e.g. a shorter test file).
    bad_hours = pd.DatetimeIndex(config.ERCOT_BAD_HOURS).intersection(raw.index)
    values_before = {str(t): raw.loc[t].round(0).to_dict() for t in bad_hours}
    blanked = raw.copy()
    blanked.loc[bad_hours] = np.nan

    # Step 1: end-stamped -> start-stamped (the value stamped 01:00 covers 00:00-01:00).
    blanked.index = blanked.index - pd.Timedelta(hours=1)

    # Step 2: start-stamped hours, so day `end` finishes with the row stamped end 23:00.
    rows_before = len(blanked)
    hourly = blanked.loc[start: pd.Timestamp(end) + pd.Timedelta(hours=config.HOURS_PER_DAY - 1)]
    record(
        "shift_and_filter_dates",
        "Stamps are moved from the end to the start of each hour (our convention everywhere), and three years are kept: 2017-2018 as history and 2019 as the test year, before COVID and the 2021 winter storm.",
        start=start,
        end=end,
        rows_before=rows_before,
        rows_after=len(hourly),
        first_timestamp=str(hourly.index[0]),
        last_timestamp=str(hourly.index[-1]),
    )

    # Step 4: fill the blank hours. limit_area="inside" never extrapolates past the ends.
    blank_times = hourly.index[hourly.isna().any(axis=1)]
    filled = hourly.interpolate(method="linear", limit_area="inside")
    dst_times = [t for t in blank_times if t + pd.Timedelta(hours=1) not in bad_hours]
    record(
        "fix_dst_spring",
        "When the clocks jump forward in March one hour does not exist, so the file leaves it empty; we fill it by linear interpolation from the neighbouring hours.",
        hours_filled=[str(t) for t in dst_times],
        values_filled=int(len(dst_times) * hourly.shape[1]),
        autumn_dst="no fix needed: the repeated hour is a single normal value in the file",
    )
    record(
        "fix_bad_hours",
        "In one hour the load is misallocated between zones (one zone nearly doubles while the others dip and the total stays smooth); that hour is replaced in every zone by linear interpolation.",
        raw_end_stamps=[str(t) for t in bad_hours],
        raw_values_mw=values_before,
        values_replaced=int(len(bad_hours) * hourly.shape[1]),
    )
    record(
        "units",
        "Values are average MW over one hour, which equals MWh for that hour, so they can be summed over time without conversion.",
        missing_values_left=int(filled.isna().sum().sum()),
    )
    return filled


def load_hourly() -> pd.DataFrame:
    """
    Load and clean the dataset named by config.DATASET and return it as an hourly table.

    This is the only place that chooses between datasets. To add one, write a
    load_<name>_raw() that returns the same kind of table and add a branch here.

    Returns:
        DataFrame, index = start of each hour, one column per series, values
        in a unit that can be summed (kWh, vehicles, MWh).
    """
    if config.DATASET == "uci_electricity":
        readings = load_uci_raw(config.RAW_FILE, config.DATA_START, config.DATA_END)
        return to_hourly(readings)  # the UCI file is 15-minute data
    if config.DATASET == "m_dense":
        return load_m_dense_raw(config.RAW_FILE, config.DATA_START, config.DATA_END)
    if config.DATASET == "ercot":
        return load_ercot_raw(config.RAW_FILE, config.DATA_START, config.DATA_END)
    raise ValueError(f"no loader for dataset {config.DATASET!r}")


# ---------------------------------------------------------------------------
# Steps 5-8: generic for any dataset
# ---------------------------------------------------------------------------

def to_hourly(readings: pd.DataFrame) -> pd.DataFrame:
    """
    Sum end-stamped 15-minute readings into hourly totals labelled by the hour's start.

    closed="right": the hour 00:00-01:00 contains the readings stamped 00:15,
    00:30, 00:45 and 01:00 (each stamp is the END of its interval).
    label="left": that hour is labelled 00:00 (its START), the convention we use everywhere.

    Args:
        readings: 15-minute DataFrame (kWh).

    Returns:
        Hourly DataFrame (kWh), index = start of each hour.
    """
    return readings.resample("h", closed="right", label="left").sum()


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Sum hourly totals into daily totals (index = midnight starting each day).

    Args:
        hourly: hourly DataFrame (kWh), start-labelled.

    Returns:
        Daily DataFrame (kWh).
    """
    return hourly.resample("D").sum()


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Sum daily totals into Monday-to-Sunday weeks labelled by the Monday.
    Partial weeks at the start or end are dropped.

    We align weeks on Mondays because every forecast origin is a Monday 00:00,
    so a "week" forecast always covers exactly the 7 days after the origin.

    Args:
        daily: daily DataFrame (kWh).

    Returns:
        Weekly DataFrame (kWh), index = the Monday that starts each week.
    """
    # "W-MON" with closed/label="left" makes bins [Monday, next Monday) labelled by that Monday.
    grouper = daily.resample("W-MON", closed="left", label="left")
    weekly = grouper.sum()
    days_in_week = grouper.size()
    # Keep only complete weeks (e.g. 2012-01-01 is a Sunday, so its week is partial).
    return weekly.loc[days_in_week == config.DAYS_PER_WEEK]


def filter_clients(hourly: pd.DataFrame, max_zero_day_fraction: float) -> tuple[pd.DataFrame, pd.Series]:
    """
    Drop clients (series) whose daily total is exactly zero on too many days.

    A zero day means no consumption at all, which in the UCI data signals a
    client that had not started yet, had left, or had a meter fault.
    M_DENSE and ERCOT have no zero days, so nothing is dropped there.

    Args:
        hourly: hourly DataFrame, one column per series.
        max_zero_day_fraction: keep series with at most this fraction of zero days.

    Returns:
        (kept hourly table, zero-day fraction of every series before filtering)
    """
    daily = to_daily(hourly)
    zero_fraction = (daily == 0).mean()
    keep = zero_fraction[zero_fraction <= max_zero_day_fraction].index
    return hourly[keep], zero_fraction


def check_coherence(hourly: pd.DataFrame, daily: pd.DataFrame, weekly: pd.DataFrame) -> dict:
    """
    Assert that hourly sums equal daily values and daily sums equal weekly values.

    The tables are built by summing, so this should always hold. It guards
    against bugs such as weeks starting on the wrong day.

    Args:
        hourly, daily, weekly: the three aggregated tables (kWh).

    Returns:
        Dict with the largest absolute differences found (for the log).

    Raises:
        AssertionError if any difference is larger than floating-point noise.
    """
    hourly_to_daily = hourly.resample("D").sum()
    daily_to_weekly = daily.resample("W-MON", closed="left", label="left").sum().loc[weekly.index]
    diff_day = float((hourly_to_daily - daily).abs().max().max())
    diff_week = float((daily_to_weekly - weekly).abs().max().max())
    # Every day must consist of exactly 24 hours (true after the DST fix keeps 96 readings per day).
    assert (hourly.resample("D").size() == config.HOURS_PER_DAY).all(), "a day does not have 24 hours"
    assert np.allclose(hourly_to_daily, daily, rtol=1e-12, atol=1e-6), f"hourly != daily (max diff {diff_day})"
    assert np.allclose(daily_to_weekly, weekly, rtol=1e-12, atol=1e-6), f"daily != weekly (max diff {diff_week})"
    return {"max_abs_diff_hourly_vs_daily": diff_day, "max_abs_diff_daily_vs_weekly": diff_week}


def main() -> None:
    """Run the whole preprocessing pipeline and save tables and log."""
    # --- Steps 1-4: dataset-specific loading and cleaning -> hourly table ----
    hourly = load_hourly()

    # --- Step 5: choose clients --------------------------------------------
    clients_before = hourly.shape[1]
    hourly, zero_fraction = filter_clients(hourly, config.MAX_ZERO_DAY_FRACTION)
    dropped = sorted(set(zero_fraction.index) - set(hourly.columns))
    record(
        "filter_clients",
        "Clients whose daily total is zero on more than 1% of days are dropped, because zero days signal a client that had not started, had left, or had a faulty meter.",
        max_zero_day_fraction=config.MAX_ZERO_DAY_FRACTION,
        clients_before=clients_before,
        clients_after=hourly.shape[1],
        clients_with_no_zero_days=int((zero_fraction == 0).sum()),
        dropped_clients=dropped,
    )

    if config.N_CLIENTS is not None:
        rng = np.random.default_rng(config.RANDOM_SEED)
        chosen = sorted(rng.choice(hourly.columns, size=config.N_CLIENTS, replace=False))
        hourly = hourly[chosen]
    record(
        "select_clients",
        "All clients that pass the zero-day filter are used, to make results less sensitive to a few unusual clients."
        if config.N_CLIENTS is None else
        f"A random sample of {config.N_CLIENTS} clients is used (seed {config.RANDOM_SEED}).",
        n_clients_setting=config.N_CLIENTS,
        clients_used=hourly.shape[1],
        client_ids=list(hourly.columns),
    )

    # --- Step 6: aggregate -------------------------------------------------
    daily = to_daily(hourly)
    weekly = to_weekly(daily)
    record(
        "aggregate",
        "Totals are formed by summing energy: hourly = 4 quarter-hours, daily = 24 hours, weekly = 7 days (Monday to Sunday, labelled by the Monday)."
        if config.DATASET == "uci_electricity" else
        "Totals are formed by summing: daily = 24 hours, weekly = 7 days (Monday to Sunday, labelled by the Monday). The data is already hourly.",
        hourly_rows=len(hourly),
        hourly_range=f"{hourly.index[0]} .. {hourly.index[-1]}",
        daily_rows=len(daily),
        daily_range=f"{daily.index[0].date()} .. {daily.index[-1].date()}",
        weekly_rows=len(weekly),
        weekly_range=f"{weekly.index[0].date()} .. {weekly.index[-1].date()}",
        partial_weeks_dropped="weeks with fewer than 7 days at the start/end",
    )

    # --- Step 7: coherence check ---------------------------------------------
    differences = check_coherence(hourly, daily, weekly)
    record(
        "check_coherence",
        "The actual data must be temporally coherent (hours add up to days, days to weeks) so that forecast incoherence can be measured against it.",
        passed=True,
        **differences,
    )

    # --- Step 8: save --------------------------------------------------------
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in [("hourly", hourly), ("daily", daily), ("weekly", weekly)]:
        table.index.name = "period_start"
        table.to_parquet(config.PROCESSED_DIR / f"{name}.parquet")
    record(
        "save",
        "The cleaned tables are saved so that all later steps start from the same data.",
        folder=str(config.PROCESSED_DIR.relative_to(config.PROJECT_ROOT)),
        files=["hourly.parquet", "daily.parquet", "weekly.parquet"],
    )
    save_log(config.OUTPUT_DIR)
    print(f"Log written to {config.OUTPUT_DIR / 'preprocessing_log.md'}")


if __name__ == "__main__":
    main()
