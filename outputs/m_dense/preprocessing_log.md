# Preprocessing log

Dataset: `m_dense`

## 1. load_raw

**Why:** The raw file holds hourly traffic intensity (vehicles per hour) for 30 sensors in Madrid; we verified its format before use.

- **file:** M_DENSE_1H.parquet
- **rows:** 17520
- **sensors:** 30
- **first_timestamp:** 2018-01-01 00:00:00
- **last_timestamp:** 2019-12-31 23:00:00
- **timestamp_convention:** start of each hour
- **all_steps_one_hour:** True
- **any_missing_values:** False
- **any_negative_values:** False

## 2. filter_dates

**Why:** The whole file is used: 2018 is the history and 2019 the test year.

- **start:** 2018-01-01
- **end:** 2019-12-31
- **rows_before:** 17520
- **rows_after:** 17520

## 3. drop_flat_sensors

**Why:** Sensors that repeat the same non-zero value for 24 hours or more are dropped: real traffic changes every hour, so these stretches are outages filled in with the last reading, not measurements.

- **max_flat_run_hours:** 24
- **sensors_before:** 30
- **sensors_after:** 19
- **dropped_sensors:** 0, 1, 3, 22, 23, 24, 25, 26, 27, 28, 29
- **longest_flat_run_of_dropped_sensors:** {'0': 265, '1': 265, '3': 77, '22': 77, '23': 77, '24': 62, '25': 265, '26': 265, '27': 265, '28': 265, '29': 265}
- **longest_flat_run_among_kept_sensors:** 4
- **mean_vehicles_per_hour_dropped:** 1075.1
- **mean_vehicles_per_hour_kept:** 267.5

## 4. filter_clients

**Why:** Clients whose daily total is zero on more than 1% of days are dropped, because zero days signal a client that had not started, had left, or had a faulty meter.

- **max_zero_day_fraction:** 0.01
- **clients_before:** 19
- **clients_after:** 19
- **clients_with_no_zero_days:** 19
- **dropped_clients:** (none)

## 5. select_clients

**Why:** All clients that pass the zero-day filter are used, to make results less sensitive to a few unusual clients.

- **n_clients_setting:** None
- **clients_used:** 19
- **client_ids:** 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21

## 6. aggregate

**Why:** Totals are formed by summing: daily = 24 hours, weekly = 7 days (Monday to Sunday, labelled by the Monday). The data is already hourly.

- **hourly_rows:** 17520
- **hourly_range:** 2018-01-01 00:00:00 .. 2019-12-31 23:00:00
- **daily_rows:** 730
- **daily_range:** 2018-01-01 .. 2019-12-31
- **weekly_rows:** 104
- **weekly_range:** 2018-01-01 .. 2019-12-23
- **partial_weeks_dropped:** weeks with fewer than 7 days at the start/end

## 7. check_coherence

**Why:** The actual data must be temporally coherent (hours add up to days, days to weeks) so that forecast incoherence can be measured against it.

- **passed:** True
- **max_abs_diff_hourly_vs_daily:** 0.0
- **max_abs_diff_daily_vs_weekly:** 0.0

## 8. save

**Why:** The cleaned tables are saved so that all later steps start from the same data.

- **folder:** data/processed/m_dense
- **files:** hourly.parquet, daily.parquet, weekly.parquet
