# Design Decisions Log

A running record of the project's design choices and the reasons for them, written to be reused in the report.
Newest decisions go at the bottom. Each entry says **what** was decided, **why**, and what the **alternatives/trade-offs** were.

---

## D1. Use all eligible clients, not a sample of 40
- **Decision:** `N_CLIENTS = None`. Every client that passes the zero-day filter (`MAX_ZERO_DAY_FRACTION = 0.01`) is used. DEBUG mode still uses 2 clients.
- **Why:** Using more clients makes the average accuracy and gap % less sensitive to a few unusual clients, and gives Experiment 3 (when does reconciliation help or hurt?) more variety across client sizes and behaviours. Compute isn't the bottleneck, because all clients are batched into a small number of model calls.
- **Alternative:** The original spec sampled 40 clients, which was cheaper and easier to inspect by hand but gave noisier conclusions.

## D2. 51 test origins: every Monday of 2014
- **Decision:** `TEST_ORIGINS = pd.date_range("2014-01-06", "2014-12-22", freq="W-MON")`, a rolling-origin (expanding-window) evaluation. Each origin forecasts the following Mon–Sun week at all three levels.
- **Why:** The test set covers every season, including summer, the August holidays, winter, Christmas and both DST changes, so the results aren't tied to one time of year. 2014-12-22 is the last Monday whose full week fits inside the data. Dec 29–31 is excluded because it isn't a full week.
- **Note on leakage:** For a given origin, earlier test weeks count as known history. That's correct, because they have already happened by then.
- **Alternative:** The original spec used 13 origins (late Sep – Dec 2014), which was cheaper but autumn-only and gave too much weight to the Christmas weeks.

## D3. Exclude 2011; use 2012-01-01 to 2014-12-31
- **Decision:** `DATA_START = "2012-01-01"`.
- **Why:** Many clients joined during 2011 and have placeholder zeros (not real consumption) before they started. Keeping 2011 would either make the zero-day filter drop all of those clients or feed fake zeros to the model as history. 2012–2013 still gives two full years of history before the first test origin, which is more than the model's context needs.
- **Alternative:** Keep 2011 and trim each client's leading zeros separately. This was rejected because it adds complexity and series of unequal length for little gain.

## D4. MASE scale computed on data before the first test origin (2012–2013)
- **Decision:** The seasonal-naive MAE used to scale MASE is computed per client and level on data before 2014-01-06.
- **Why:** It uses no test-period data, and two years is plenty to estimate a stable scale.

## D5. Forecasting runs on the local GPU server, not Colab
- **Decision:** Run `forecast.py` on one RTX A5000 (24 GB) chosen with `CUDA_VISIBLE_DEVICES`. The code must still work on CPU.
- **Why:** These GPUs are faster than a free Colab T4 and have no session time limits. Because the GPUs are shared with other users, clients are processed in chunks to stay within the free memory, and progress is saved after each origin so a crash or interrupted job doesn't lose work.

## D6. DST day inside the test period (noted limitation)
- **Decision:** Apply the same DST fix everywhere: interpolate the zeroed 1–2 am hour in March and halve the doubled 1–2 am hour in October.
- **Why / caveat:** Both 2014 DST days fall inside the test period. On those two days, the "actual" values for 1–2 am are estimates rather than measurements. This affects 2 of about 8,500 test hours per client and should be mentioned as a minor limitation.

## D7. Keep the pipeline reusable for other datasets
- **Decision:** Only `load_<dataset>_raw()` in `preprocess.py` contains dataset-specific logic (for UCI: file format, DST fixes, kW→kWh). All later steps only read the processed tables (time index × one column per series, in a unit that can be summed) and the working table. The S matrix is built from config values (`HOURS_PER_DAY`, `DAYS_PER_WEEK`), and a `DATASET` setting keeps each dataset's files under `data/processed/<dataset>/` and `outputs/<dataset>/`.
- **Why:** The team plans to apply the same setup to other, similar time-series datasets. This way, adding a dataset means writing one loader function and changing one line of config.
- **Alternative:** Dataset classes or a plugin registry. Rejected as more complex than the project needs.

## D8. DST fix applied per client, using the rows that are actually affected
- **Decision:** The affected rows are the ones stamped 01:00, 01:15, 01:30, 01:45 on the DST days (found empirically). **March:** among those rows, replace only values that are exactly 0 with linear interpolation from neighbouring readings; clients that weren't zeroed are left untouched. **October:** divide those rows by 2 for **all** clients, as the UCI documentation describes.
- **Why:** In March, an exact zero is an unambiguous sign that a value is affected, so we can fix only the affected values without guessing. In October, telling whether a value is doubled would need a fuzzy threshold: about 20–30 mostly large clients show ratios of 1.2–1.6 against neighbouring hours. Halving all clients follows the documented behaviour. For a client that wasn't really doubled, the error is half of one hour on one day per year.
- **Alternative:** Per-client ratio detection in October. Rejected as arbitrary and harder to explain.

## D9. Zero-day threshold 1%; keep clients with a few zero days in 2014
- **Decision:** `MAX_ZERO_DAY_FRACTION = 0.01`, applied to 2012–2014, gives **316 clients**. Clients with 1–2 zero days in 2014 are kept (25 clients, mostly zero on Christmas Day).
- **Why:** The zero-day distribution is bimodal with an empty gap between 1% and 2%, so the threshold sits in a natural break and the result doesn't depend on the exact value. The 2014 zeros look like genuine closures (Christmas), which a real forecaster also faces, so excluding them would make the test unrealistically easy.
- **Alternative:** Also require no zero days in 2014, which would leave 291 clients.

## D10. TimesFM-3 settings: maximum context, median point forecast, benchmark flags
- **Decision:** Hourly `CONTEXT_LEN = 15360` (the model's maximum, about 21 months of hours). Daily and weekly always use their full history (≤ 15,360). The point forecast is the **median** (0.5 quantile). Inference uses Google's zero-shot benchmark settings: `use_symmetric_averaging=True` and `make_positive=True` (forecasts clipped at 0 because the history is non-negative). The model is checkpoint `google/timesfm-3.0-pytorch`, run in univariate mode, with batch size 32.
- **Why:** The maximum context gives the model as much history as it can use and is easy to justify. Timing on one origin with all 316 clients (one RTX A5000): 49 s at 15,360 vs 13 s at 4,096, so a full run takes about 45 min, which is affordable. On that single origin, MAE ÷ mean load was 0.081 at 15,360 vs about 0.09 at 1,024–4,096 (only a hint from one week, not evidence). The 15,360 limit comes from `_MAX_CONTEXT_LENGTH` in `timesfm3/torch/timesfm3_forecaster.py` and the README. The 16,384 figure in SKILL.md is for TimesFM 2.5.
- **Note:** Because `make_positive` clips at 0 inside the model, base forecasts are never negative. Any negative values come only from reconciliation (OLS/WLS) and are counted, not clipped.
- **Alternative:** A shorter context (e.g. 4,096), about 4× faster with no clear accuracy benefit.

## D11. Extra datasets must be held out from TimesFM-3's pretraining data
- **Decision:** Besides UCI we use **M_DENSE** (Madrid traffic) and **ERCOT** (Texas load). We do **not** use Australian Electricity Demand, London Smart Meters or Melbourne Pedestrian Counts.
- **Why:** The TimesFM-3 model card (`google/timesfm-3.0-pytorch`) says the model was pretrained on "GiftEvalPretrain excluding the datasets that overlap with fev-bench", Wikipedia page views, Google Trends and synthetic data. The three rejected datasets are folders in GiftEvalPretrain, so forecasts on them would not be zero-shot. UCI and M_DENSE are in the GIFT-Eval **test** set, and M_DENSE and ERCOT are in **fev-bench**, so all three are held out.
- **Caveat:** This was checked against the model card and the folder names of the Hugging Face datasets (2026-11-24). We did not find a TimesFM-3 paper with a full dataset list.
- **Also rejected:** GIFT-Eval `solar` (only one year, so the model can never see a full year of history), `SZ_TAXI`/`LOOP_SEATTLE` (speeds, which cannot be summed), `ett`/`jena_weather` (levels such as temperature), `bitbrains`/`bizitobs` (a month or less).

## D12. M_DENSE: 1 year of history + 52 test weeks; drop 11 sensors with filled-in outages
- **Data:** `autogluon/fev_datasets`, config `M_DENSE/1H`: 30 Madrid traffic sensors, hourly, 2018-01-01 to 2019-12-31, start-stamped, no missing or negative values, no DST problem. Each value is a traffic intensity in vehicles per hour (mean of the 15-minute readings), so hourly values sum to vehicle counts.
- **Set-up:** `DATA_START = 2018-01-01` (a Monday), test origins = 52 Mondays from 2018-12-31 to 2019-12-23. The first origin has 52 weeks of history; UCI has 104.
- **Why not UCI's 2:1 split:** The model is not trained, so the split ratio does not matter. What matters is (a) at least one full year of history, so the model has seen every season once, and (b) a test year that covers every season, as for UCI. With two years of data, 1 + 1 is the only split that gives both.
- **Sensor filter:** Sensors that repeat the same **non-zero** value for 24 hours or more (`MAX_FLAT_RUN_HOURS`) are dropped. This removes 11 of 30 sensors (0, 1, 3, 22-29) and leaves **19**, whose longest such run is 4 hours.
- **Why:** These stretches are outages filled in with the last reading. Seven sensors freeze together for 265 hours (11 days) from 2019-07-28, at daytime values such as 1,800 vehicles/hour, and four more freeze for up to 77 hours in the last test week. In the test year the "actual" values of those weeks are not measurements.
- **Limitation:** The dropped sensors include the seven busiest ones (mean about 1,075 vehicles/hour for the dropped group vs 268 for the kept group), so results describe small and medium roads.
- **Not applied to UCI:** In UCI, repeated values are mostly zeros (closed at night or on holidays) or the minimum load of a few very small clients (e.g. MT_003), and clients do not freeze together. Applying the non-zero rule to UCI would drop 3 clients; we keep the published UCI results unchanged.
- **Left as is:** 83 zero hours (0.025%, mostly 1-4 am), 8 isolated hourly spikes, and low traffic on Spanish public holidays and in August.

## D13. ERCOT: 2 years of history + 52 test weeks in 2019; three small fixes
- **Data:** `autogluon/fev_datasets`, config `ercot/1H`: hourly load of the 8 ERCOT weather zones, 2004-01-01 to 2021-08-31. Values are average MW over the hour, which equals MWh for that hour.
- **Set-up:** `DATA_START = 2017-01-01` (a Sunday, like UCI's 2012-01-01), `DATA_END = 2019-12-31`, test origins = 52 Mondays from 2018-12-31 to 2019-12-23. This mirrors UCI (2 years history + 1 test year) and uses the same test year as M_DENSE. 2019 avoids COVID (2020) and the February 2021 winter storm.
- **Fix 1, time stamps:** The file stamps each value with the END of its hour (first row 01:00). We move the stamps back one hour to the start, our convention everywhere.
- **Fix 2, spring DST:** The hour that does not exist when the clocks jump forward is empty in the file (one per year; 2017-03-12, 2018-03-11, 2019-03-10, 02:00 start-stamped). We fill it by linear interpolation: 24 values. The autumn DST hour is a single normal value and needs no fix.
- **Fix 3, one bad hour:** At 2018-05-15 13:00 (raw stamp) SOUTH_C reads 14,167 MW while its neighbours are about 7,900-8,900 and the other seven zones dip; the total over zones stays smooth, so the load was misallocated between zones. We replace that hour in all 8 zones by interpolation (`ERCOT_BAD_HOURS`). It lies in the history, not in the test year.
- **Limitations:** Only 8 series, so averages depend on single zones. FAR_WEST grows by about 43% from 2017 to 2019 (oil-field load), so its forecasts may run low.

## D14. Experiment 3: how "when does reconciliation help?" is measured
- **Decision:** `src/experiment3_patterns.py` uses only saved outputs (no model runs), with WLS as the method of interest, at two levels of detail:
  - **Per series:** features measured on the history **before the first test origin**, so they are known in advance (size, week-to-week and same-hour-last-week noise, regularity of the weekly shape, trend, seasonal swing, share of dip weeks). These are related to the gain % = (1 − MASE_wls / MASE_base) × 100 with **Spearman rank correlations**, so a few extreme series cannot dominate.
  - **Per series and week (weekly level):** the errors of the direct weekly forecast and of the sum of the 168 hourly forecasts, in % of the actual week, and their gap. Weeks are grouped by gap quartile, by whether the two errors have the same or opposite sign, by which forecast was closer, and by how unusual the week was.
  - **"Unusual week":** the week's total vs the mean of the 4 weeks before it, binned at ±3% and ±10%. This is done both for the **last** week before the origin (known when forecasting) and for the **target** week (only known afterwards, e.g. holidays).
- **Why:** The per-series features answer "can we tell in advance which series benefit?". The per-week groupings show the mechanism, e.g. WLS helps when the hourly sum is the better weekly forecast and the two base forecasts disagree.
- **Caveats:**
  - ERCOT has only 8 series, so its rank correlations are not meaningful. Its `dip_weeks` row is `nan` because no ERCOT zone has a dip week.
  - M_DENSE has one year of history, so its `trend` feature compares the two halves of 2018 and mostly measures seasonality, not growth.
  - The UCI part of the committed Experiment 3 outputs comes from a separate UCI forecast run, not the one behind the UCI Tables A/B. TimesFM-3 on GPU is not bit-for-bit repeatable, so the numbers differ by about 0.1%.

---

## Raw-data findings (step 1 inspection, 2026-11-22)
- **Format:** `;`-separated, **decimal commas** (`2,538...`), first column unnamed (`""`) holding the timestamp, then 370 columns `MT_001`…`MT_370`. Read with `pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)` in about 7 s. No NaNs. All gaps are exactly 15 min.
- **Shape:** 140,256 rows × 370 clients, from `2011-01-01 00:15:00` to `2015-01-01 00:00:00`.
- **Timestamp convention: end of interval.** The first row is 00:15, the last row is midnight on 2015-01-01, and assigning each row to the day of (timestamp − 1 min) gives exactly 96 rows for every one of 1,461 days. So hour 00:00–01:00 = rows stamped 00:15, 00:30, 00:45, 01:00.
- **DST days found:** March 2012-03-25, 2013-03-31, 2014-03-30 and October 2012-10-28, 2013-10-27, 2014-10-26 (last Sundays). **The affected rows are stamped 01:00, 01:15, 01:30, 01:45**, which is one 15-min row earlier than the end-of-interval convention would predict. We locate them empirically.
- **DST effect is not identical for all clients.** Among the 316 kept clients: in March, 297/297/315 have zeros (2012/13/14) while about 17 are unaffected; in October, about 278–295 are roughly doubled while about 19–32 are not clearly doubled (ratio 1.0–1.6). These are mostly large clients (median about 12,000 kWh/day vs about 3,500 overall).
- **Client start dates:** 160 clients have their first non-zero reading at exactly 2012-01-01 00:15, which supports `DATA_START = 2012-01-01`.
- **Zero-day fraction (2012–2014) is clearly bimodal:** 290 clients have 0%, 25 have 0–0.5%, 1 has 0.5–1%, **none have 1–2%**, and 54 have more than 2%. The 1% filter therefore keeps **316 clients**, and any threshold between 1% and 2% gives the same result.
- **Zeros inside 2014:** 25 kept clients have 1–2 zero days in 2014. 22 of those zeros are on **2014-12-25 (Christmas)**, which looks like real closures rather than faults.

---

## Open items
- (none at the moment. Context length, point forecast, batch size and the raw-file findings are settled in D8–D10 and the findings section above.)
