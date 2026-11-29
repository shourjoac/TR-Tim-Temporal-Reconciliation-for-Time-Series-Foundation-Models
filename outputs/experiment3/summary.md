# Experiment 3: when does reconciliation help?

## uci_electricity

316 series; part B uses 16116 series-weeks from 51 test origins.

**A. Rank correlation of series features with the WLS gain %, the mean gap, and how weak the weekly forecast is** (-1..1; near 0 = no relation)

| feature | gain_wls_weekly | gain_wls_daily | gain_wls_hourly | mean_gap | weekly_vs_hourly_mase |
|---|---|---|---|---|---|
| log_size | -0.09 | 0.06 | 0.10 | -0.20 | -0.05 |
| week_noise | 0.03 | 0.02 | -0.24 | 0.85 | -0.18 |
| hour_noise | 0.01 | -0.01 | -0.26 | 0.79 | -0.10 |
| profile_r2 | -0.12 | 0.08 | 0.13 | -0.47 | -0.04 |
| trend | 0.10 | -0.04 | -0.08 | 0.17 | 0.01 |
| season_swing | 0.09 | -0.05 | -0.21 | 0.68 | -0.07 |
| dip_weeks | 0.08 | 0.15 | -0.26 | 0.49 | -0.19 |
| base_mase_hourly | -0.04 | -0.06 | -0.09 | 0.19 | 0.01 |
| base_mase_weekly | 0.19 | -0.29 | -0.20 | 0.12 | 0.64 |
| weekly_vs_hourly_mase | 0.36 | -0.34 | -0.24 | -0.02 | 1.00 |

**B1. By size of the gap between the hourly sum and the weekly forecast**

| gap | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| Q1 smallest gap | 4029 | 0.31 | -0.37 | -0.39 | 52.07 | 0.02 | -0.01 |
| Q2 | 4029 | 1.02 | -0.15 | -0.23 | 52.99 | 0.07 | 0.00 |
| Q3 | 4029 | 2.03 | -0.09 | -0.36 | 58.00 | 0.24 | -0.01 |
| Q4 largest gap | 4029 | 4.55 | 3.41 | 1.37 | 64.01 | 1.54 | -0.52 |

**B2. By whether the two base forecasts err in the same direction**

| opposite_sign | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| opposite sign | 2929 | 2.74 | 0.59 | -0.32 | 71.42 | 1.09 | -0.00 |
| same sign | 13187 | 1.23 | 0.73 | 0.19 | 53.51 | 0.33 | -0.16 |

**B3. By which base forecast was closer to the actual week**

| hourly_sum_better | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| hourly sum more accurate | 8453 | 1.54 | 1.58 | 0.64 | 90.49 | 1.67 | -0.56 |
| weekly more accurate | 7663 | 1.36 | -0.27 | -0.50 | 19.57 | -0.86 | 0.33 |

**B4. By how unusual the LAST week before the origin was** (known when forecasting)

| last_week_change | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| drop >10% | 1244 | 2.96 | 1.10 | -1.00 | 61.74 | 1.39 | -0.85 |
| drop 3-10% | 3458 | 1.48 | 0.29 | -0.20 | 55.09 | 0.30 | -0.03 |
| stable +-3% | 6790 | 1.06 | 0.39 | -0.10 | 55.61 | 0.31 | -0.13 |
| rise 3-10% | 3317 | 1.66 | 0.71 | 0.66 | 59.45 | 0.40 | 0.04 |
| rise >10% | 1307 | 3.36 | 3.01 | 1.52 | 55.70 | 0.99 | -0.21 |

**B5. By how unusual the TARGET week turned out to be** (not known when forecasting)

| target_week_change | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| drop >10% | 1253 | 3.02 | 17.98 | 13.03 | 67.20 | 2.96 | -1.58 |
| drop 3-10% | 3436 | 1.51 | 3.39 | 2.44 | 61.00 | 0.47 | -0.09 |
| stable +-3% | 6780 | 1.15 | 0.11 | -0.21 | 52.49 | 0.14 | 0.00 |
| rise 3-10% | 3314 | 1.50 | -3.16 | -2.71 | 57.54 | 0.22 | 0.02 |
| rise >10% | 1333 | 2.62 | -9.87 | -9.57 | 55.89 | 0.35 | 0.05 |

## m_dense

19 series; part B uses 988 series-weeks from 52 test origins.

**A. Rank correlation of series features with the WLS gain %, the mean gap, and how weak the weekly forecast is** (-1..1; near 0 = no relation)

| feature | gain_wls_weekly | gain_wls_daily | gain_wls_hourly | mean_gap | weekly_vs_hourly_mase |
|---|---|---|---|---|---|
| log_size | 0.19 | 0.13 | -0.30 | -0.21 | 0.37 |
| week_noise | 0.31 | -0.22 | -0.38 | 0.56 | -0.18 |
| hour_noise | -0.29 | 0.01 | -0.17 | 0.79 | 0.09 |
| profile_r2 | 0.16 | -0.02 | 0.35 | -0.71 | -0.21 |
| trend | 0.11 | -0.37 | -0.14 | 0.18 | 0.23 |
| season_swing | 0.07 | -0.02 | -0.49 | 0.53 | 0.15 |
| dip_weeks | 0.51 | -0.12 | -0.34 | 0.31 | -0.47 |
| base_mase_hourly | -0.73 | 0.00 | 0.42 | 0.51 | 0.10 |
| base_mase_weekly | -0.66 | 0.13 | 0.30 | 0.51 | 0.51 |
| weekly_vs_hourly_mase | -0.14 | 0.21 | -0.26 | 0.18 | 1.00 |

**B1. By size of the gap between the hourly sum and the weekly forecast**

| gap | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| Q1 smallest gap | 247 | 0.44 | 0.09 | 0.05 | 65.18 | 0.16 | -0.02 |
| Q2 | 247 | 1.53 | -0.28 | -0.96 | 56.28 | 0.15 | -0.04 |
| Q3 | 247 | 3.48 | 1.56 | -0.78 | 67.21 | 0.79 | -0.10 |
| Q4 largest gap | 247 | 9.28 | 6.65 | -2.94 | 66.40 | 2.24 | -0.61 |

**B2. By whether the two base forecasts err in the same direction**

| opposite_sign | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| opposite sign | 245 | 4.47 | 2.97 | -2.93 | 75.51 | 1.57 | -0.27 |
| same sign | 743 | 1.85 | 1.69 | -0.57 | 59.89 | 0.59 | -0.17 |

**B3. By which base forecast was closer to the actual week**

| hourly_sum_better | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| hourly sum more accurate | 530 | 2.59 | 5.28 | 2.19 | 93.96 | 2.18 | -0.64 |
| weekly more accurate | 458 | 2.19 | -1.78 | -5.04 | 28.82 | -0.73 | 0.33 |

**B4. By how unusual the LAST week before the origin was** (known when forecasting)

| last_week_change | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| drop >10% | 153 | 5.14 | 1.24 | -4.08 | 65.36 | 1.61 | -0.26 |
| drop 3-10% | 170 | 3.66 | 1.33 | -2.48 | 67.06 | 0.94 | -0.06 |
| stable +-3% | 310 | 1.52 | 2.34 | 0.41 | 56.45 | 0.40 | -0.18 |
| rise 3-10% | 210 | 1.46 | 1.95 | 0.02 | 65.24 | 0.80 | -0.13 |
| rise >10% | 145 | 2.68 | 2.99 | -1.59 | 71.72 | 0.87 | -0.39 |

**B5. By how unusual the TARGET week turned out to be** (not known when forecasting)

| target_week_change | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| drop >10% | 151 | 6.94 | 18.05 | 9.96 | 90.73 | 3.94 | -1.28 |
| drop 3-10% | 171 | 3.64 | 4.12 | -0.21 | 74.27 | 1.08 | -0.34 |
| stable +-3% | 310 | 1.36 | 0.29 | -1.62 | 52.26 | -0.04 | -0.00 |
| rise 3-10% | 211 | 1.80 | -2.12 | -3.24 | 59.24 | 0.37 | -0.04 |
| rise >10% | 145 | 2.40 | -7.51 | -9.84 | 54.48 | -0.16 | 0.48 |

## ercot

8 series; part B uses 416 series-weeks from 52 test origins.

**A. Rank correlation of series features with the WLS gain %, the mean gap, and how weak the weekly forecast is** (-1..1; near 0 = no relation)

| feature | gain_wls_weekly | gain_wls_daily | gain_wls_hourly | mean_gap | weekly_vs_hourly_mase |
|---|---|---|---|---|---|
| log_size | 0.10 | -0.52 | 0.12 | 0.26 | -0.12 |
| week_noise | 0.14 | 0.02 | -0.33 | 0.86 | 0.31 |
| hour_noise | 0.17 | 0.19 | -0.48 | 0.90 | 0.45 |
| profile_r2 | -0.21 | -0.50 | 0.07 | 0.19 | -0.19 |
| trend | 0.33 | 0.52 | -0.29 | -0.29 | 0.38 |
| season_swing | 0.19 | 0.10 | -0.45 | 0.88 | 0.43 |
| dip_weeks | nan | nan | nan | nan | nan |
| base_mase_hourly | -0.02 | 0.57 | 0.05 | -0.10 | 0.02 |
| base_mase_weekly | 0.81 | 0.19 | -0.69 | 0.38 | 0.83 |
| weekly_vs_hourly_mase | 0.69 | 0.31 | -0.95 | 0.55 | 1.00 |

**B1. By size of the gap between the hourly sum and the weekly forecast**

| gap | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| Q1 smallest gap | 104 | 0.49 | -0.25 | -0.23 | 52.88 | 0.09 | 0.08 |
| Q2 | 104 | 1.46 | -0.12 | -0.28 | 54.81 | 0.29 | -0.06 |
| Q3 | 104 | 2.97 | -1.18 | -1.17 | 63.46 | 0.62 | -0.10 |
| Q4 largest gap | 104 | 6.06 | -2.18 | 1.35 | 67.31 | 1.25 | 0.19 |

**B2. By whether the two base forecasts err in the same direction**

| opposite_sign | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| opposite sign | 76 | 4.62 | -1.94 | 0.82 | 71.05 | 1.45 | 0.26 |
| same sign | 340 | 1.70 | -0.71 | -0.28 | 57.06 | 0.36 | -0.02 |

**B3. By which base forecast was closer to the actual week**

| hourly_sum_better | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| hourly sum more accurate | 236 | 2.29 | -1.52 | -0.36 | 86.44 | 1.55 | -0.57 |
| weekly more accurate | 180 | 1.72 | -0.17 | 0.28 | 24.44 | -0.73 | 0.81 |

**B4. By how unusual the LAST week before the origin was** (known when forecasting)

| last_week_change | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| drop >10% | 38 | 1.95 | 1.85 | 2.88 | 42.11 | -0.16 | 0.83 |
| drop 3-10% | 88 | 1.86 | -2.43 | -0.91 | 60.23 | 0.49 | -0.23 |
| stable +-3% | 134 | 2.34 | -2.39 | -1.62 | 58.21 | 0.53 | 0.14 |
| rise 3-10% | 108 | 1.98 | -0.88 | 0.17 | 65.74 | 0.75 | -0.12 |
| rise >10% | 48 | 2.00 | 3.59 | 2.83 | 62.50 | 0.94 | -0.09 |

**B5. By how unusual the TARGET week turned out to be** (not known when forecasting)

| target_week_change | cases | median_gap | bias_weekly | bias_hourly_sum | wls_helps_pct | mean_gain_weekly | mean_gain_hourly |
|---|---|---|---|---|---|---|---|
| drop >10% | 41 | 2.76 | 8.53 | 9.51 | 53.66 | 0.48 | 1.08 |
| drop 3-10% | 91 | 2.71 | 1.92 | 3.14 | 67.03 | 0.77 | 0.03 |
| stable +-3% | 128 | 1.53 | -0.62 | 0.19 | 59.38 | 0.61 | -0.18 |
| rise 3-10% | 108 | 1.90 | -4.36 | -3.43 | 62.04 | 0.57 | -0.24 |
| rise >10% | 48 | 2.38 | -7.53 | -7.57 | 45.83 | 0.12 | 0.28 |

## Feature definitions

- **log_size:** log10 of the mean hourly value (how big the series is)
- **week_noise:** mean |change from one week to the next| / mean week (how unstable the weekly total is)
- **hour_noise:** mean |change from the same hour last week| / mean hour (how unstable the hourly shape is)
- **profile_r2:** share of hourly variance explained by the average week (how regular the weekly shape is)
- **trend:** mean of the last year of history / mean of the year before - 1 (growth)
- **season_swing:** (highest - lowest 13-week average) / mean week (how much the level moves over the year)
- **dip_weeks:** share of weeks more than 20% below the median of their neighbours (holidays, closures, outages)
