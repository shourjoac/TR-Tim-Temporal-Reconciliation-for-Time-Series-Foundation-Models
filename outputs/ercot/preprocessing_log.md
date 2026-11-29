# Preprocessing log

Dataset: `ercot`

## 1. load_raw

**Why:** The raw file holds hourly average load (MW) for the 8 ERCOT weather zones; we verified its format before use.

- **file:** ercot_1H.parquet
- **rows:** 154872
- **zones:** COAST, EAST, FAR_WEST, NORTH, NORTH_C, SOUTHERN, SOUTH_C, WEST
- **first_timestamp:** 2004-01-01 01:00:00
- **last_timestamp:** 2021-09-01 00:00:00
- **timestamp_convention:** end of each hour (first row 01:00, last row midnight)
- **all_steps_one_hour:** True
- **missing_values_per_zone:** 18
- **any_zero_or_negative_values:** False

## 2. shift_and_filter_dates

**Why:** Stamps are moved from the end to the start of each hour (our convention everywhere), and three years are kept: 2017-2018 as history and 2019 as the test year, before COVID and the 2021 winter storm.

- **start:** 2017-01-01
- **end:** 2019-12-31
- **rows_before:** 154872
- **rows_after:** 26280
- **first_timestamp:** 2017-01-01 00:00:00
- **last_timestamp:** 2019-12-31 23:00:00

## 3. fix_dst_spring

**Why:** When the clocks jump forward in March one hour does not exist, so the file leaves it empty; we fill it by linear interpolation from the neighbouring hours.

- **hours_filled:** 2017-03-12 02:00:00, 2018-03-11 02:00:00, 2019-03-10 02:00:00
- **values_filled:** 24
- **autumn_dst:** no fix needed: the repeated hour is a single normal value in the file

## 4. fix_bad_hours

**Why:** In one hour the load is misallocated between zones (one zone nearly doubles while the others dip and the total stays smooth); that hour is replaced in every zone by linear interpolation.

- **raw_end_stamps:** 2018-05-15 13:00:00
- **raw_values_mw:** {'2018-05-15 13:00:00': {'COAST': 13066.0, 'EAST': 1624.0, 'FAR_WEST': 2596.0, 'NORTH': 820.0, 'NORTH_C': 13750.0, 'SOUTHERN': 4030.0, 'SOUTH_C': 14167.0, 'WEST': 1344.0}}
- **values_replaced:** 8

## 5. units

**Why:** Values are average MW over one hour, which equals MWh for that hour, so they can be summed over time without conversion.

- **missing_values_left:** 0

## 6. filter_clients

**Why:** Clients whose daily total is zero on more than 1% of days are dropped, because zero days signal a client that had not started, had left, or had a faulty meter.

- **max_zero_day_fraction:** 0.01
- **clients_before:** 8
- **clients_after:** 8
- **clients_with_no_zero_days:** 8
- **dropped_clients:** (none)

## 7. select_clients

**Why:** All clients that pass the zero-day filter are used, to make results less sensitive to a few unusual clients.

- **n_clients_setting:** None
- **clients_used:** 8
- **client_ids:** COAST, EAST, FAR_WEST, NORTH, NORTH_C, SOUTHERN, SOUTH_C, WEST

## 8. aggregate

**Why:** Totals are formed by summing: daily = 24 hours, weekly = 7 days (Monday to Sunday, labelled by the Monday). The data is already hourly.

- **hourly_rows:** 26280
- **hourly_range:** 2017-01-01 00:00:00 .. 2019-12-31 23:00:00
- **daily_rows:** 1095
- **daily_range:** 2017-01-01 .. 2019-12-31
- **weekly_rows:** 156
- **weekly_range:** 2017-01-02 .. 2019-12-23
- **partial_weeks_dropped:** weeks with fewer than 7 days at the start/end

## 9. check_coherence

**Why:** The actual data must be temporally coherent (hours add up to days, days to weeks) so that forecast incoherence can be measured against it.

- **passed:** True
- **max_abs_diff_hourly_vs_daily:** 0.0
- **max_abs_diff_daily_vs_weekly:** 0.0

## 10. save

**Why:** The cleaned tables are saved so that all later steps start from the same data.

- **folder:** data/processed/ercot
- **files:** hourly.parquet, daily.parquet, weekly.parquet
