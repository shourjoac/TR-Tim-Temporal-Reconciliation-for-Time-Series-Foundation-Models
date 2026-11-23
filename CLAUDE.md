# Project: TR-Tim — Temporal Reconciliation for TimesFM-3 Forecasts

You are helping a team of 4 graduate students build the code for a course project. The team is new to time-series forecasting, so the codebase must be **simple, readable and heavily documented**. Please read this whole prompt before writing any code, then build the project step by step as described at the end.

---

## 1. What the project is about (background)

We use Google's **TimesFM-3**, a pretrained time-series foundation model, to make **zero-shot** forecasts (no training or fine-tuning — we just give it past data and it predicts the future).

We forecast electricity use at three time resolutions, **separately**:
- **hourly** (168 hours ahead = one week),
- **daily** (7 days ahead),
- **weekly** (1 week ahead).

Because the three forecasts are made independently, they usually don't add up: e.g. the 24 hourly forecasts for Monday might sum to 100 kWh while the daily forecast for Monday says 110 kWh. This mismatch is called **temporal incoherence**.

**Forecast reconciliation** is a cheap post-processing step that adjusts the forecasts so they add up correctly. We test whether this also improves accuracy.

**Research questions:**
1. How inconsistent are zero-shot TimesFM-3 forecasts across hourly, daily and weekly resolutions? (Experiment 1)
2. Does reconciliation improve accuracy compared with the original forecasts? (Experiment 2)
3. (Optional, later) When does reconciliation help or hurt? (Experiment 3 — only needs the saved outputs from 1 and 2, no new model runs)

---

## 2. Code style requirements (very important)

- **Keep it simple.** Plain functions, pandas and numpy. No frameworks, no config libraries (no Hydra etc.), no complex class hierarchies, no argparse beyond what's strictly necessary. Use classes only if genuinely needed.
- **Every file** starts with a **file header docstring**: what the file does, what it reads, what it writes, and how to run it.
- **Every function** has a **docstring header**: purpose, arguments (with types/shapes), return value, and a short example if helpful.
- **Every class** (if any) has a class docstring explaining what it represents and its attributes.
- **Inline comments** explain *why* each non-obvious line exists, written for a reader who is new to time series. E.g. explain why we divide by 4, why we align on Mondays, what the S matrix rows mean.
- **Notebooks** start with a markdown cell explaining the notebook's purpose, and each section has a markdown cell explaining what the following code does. Notebooks should import functions from `src/` rather than duplicating logic.
- All tunable choices live in **one file, `src/config.py`**, with a comment on each setting.
- Use type hints. Prefer clear variable names over short ones.

---

## 3. Repository layout

```
tr-tim/
├── README.md                  # how to set up and run everything, in order
├── DECISIONS.md               # running log of design decisions + reasons (for the report). Append every new decision here.
├── requirements.txt
├── .gitignore                 # ignore data/ and large outputs
├── src/
│   ├── config.py              # all settings in one place
│   ├── preprocess.py          # raw UCI file -> cleaned hourly/daily/weekly tables + log
│   ├── forecast.py            # run TimesFM-3 -> working table of base forecasts
│   ├── reconcile.py           # bottom-up, OLS, structural WLS
│   ├── metrics.py             # gap %, MAE, MASE, result tables
│   └── run_experiments.py     # reconciliation + metrics on saved forecasts -> tables
├── tests/
│   └── test_reconcile.py      # checks on synthetic data
├── notebooks/
│   ├── 01_explore_data.ipynb
│   └── 02_results.ipynb
├── data/
│   ├── raw/                   # LD2011_2014.txt goes here (not committed)
│   └── processed/<dataset>/   # hourly.parquet, daily.parquet, weekly.parquet (one subfolder per DATASET)
└── outputs/<dataset>/         # one subfolder per DATASET (see DECISIONS.md D7)
    ├── forecasts.parquet      # the working table (base + reconciled)
    ├── preprocessing_log.json
    ├── tables/                # CSV + markdown result tables
    └── figures/
```

---

## 4. Environment

- Python 3.10+, `pandas`, `numpy`, `pyarrow`, `matplotlib`, `pytest`, `timesfm[torch]`.
- **Data prep, reconciliation, metrics:** run on CPU (laptop is fine).
- **Forecasting:** runs on the **local GPU server** (8× NVIDIA RTX A5000, 24 GB each, shared with other users) via `CUDA_VISIBLE_DEVICES=<free gpu> python src/forecast.py`. Pick a GPU with free memory (`nvidia-smi`). It must also work (slowly) on CPU.

### TimesFM-3 — do not guess the API
- Official repo: https://github.com/google-research/timesfm
- The repo has an `AGENTS.md` that points to an official Agent Skill at `timesfm-forecasting/SKILL.md`. **Clone the repo, follow AGENTS.md to install the skill into this project's `.claude/skills/` directory, and read SKILL.md before writing `forecast.py`.**
- The repo contains both TimesFM 2.5 (`src/timesfm/`) and **TimesFM 3.0 (`src/timesfm3/`)**. We use **TimesFM 3.0 only.**
- Use the model in **univariate** mode (each client's series forecast on its own). No covariates, no multivariate mode, no fine-tuning.
- Check from the docs: maximum context length, how to batch, and what the point-forecast output is (mean vs median). Write the chosen point forecast into a comment and into the README.

---

## 5. The dataset

**UCI ElectricityLoadDiagrams20112014** — https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 (CC BY 4.0). The team will download the zip and place `LD2011_2014.txt` in `data/raw/`.

Known facts (from the UCI page):
- One text file, CSV with **semicolon `;` separators**, ~678 MB uncompressed.
- First column: timestamp `yyyy-mm-dd hh:mm:ss`, **Portuguese local time**. Then **one column per client**, 370 clients (likely named `MT_001`…`MT_370` — verify).
- One row per **15-minute interval**, 96 rows per day, ~140,256 rows (2011–2014).
- Values are **kW** (average power over the 15 minutes). **Divide by 4 to get kWh** (energy used in that 15 minutes). We work in kWh because energy can be summed over time; power cannot.
- No missing values, but:
  - **Clients added after 2011 have zeros** before they started.
  - **DST, March** (23-hour day): values between 1:00 and 2:00 am are **zero for all clients**.
  - **DST, October** (25-hour day): values between 1:00 and 2:00 am **contain two hours' consumption**.
  - Every day still has exactly 96 readings.

Things to **verify by inspecting the file** (and document what you find in the log and README):
- Decimal separator: probably commas (`2,53`), so likely `pd.read_csv(..., sep=";", decimal=",")`.
- Timestamp convention: the first row is probably `2011-01-01 00:15:00`, meaning each timestamp marks the **end** of its 15-minute interval. If so, the hour 00:00–01:00 consists of the readings stamped 00:15, 00:30, 00:45, 01:00 (use `resample("h", closed="right", label="left")`). If the timestamps mark the start instead, adjust.
- Exact DST dates: find them empirically (March: the day where the 1–2 am hour is zero for all clients; October: the last Sunday of October — confirm the 1–2 am values look roughly doubled).

---

## 6. Settings for `config.py`

Use these defaults (each with a comment):

```python
DATA_START = "2012-01-01"          # drop 2011: many clients have placeholder zeros
DATA_END   = "2014-12-31"          # inclusive, end of dataset
N_CLIENTS  = None                  # None = use ALL clients that pass the zero-day filter; an int samples that many
RANDOM_SEED = 42                   # for reproducible client sampling
MAX_ZERO_DAY_FRACTION = 0.01       # drop clients where >1% of days have zero total (after DST fix)

# Test Mondays: 51 weekly forecast origins (all of 2014), each Monday 00:00. Covers every season.
# 2014-01-06 is the first Monday of 2014 (leaves 2012-2013 as history); 2014-12-22 is the last Monday whose full week (Mon-Sun) is inside the data.
TEST_ORIGINS = pd.date_range("2014-01-06", "2014-12-22", freq="W-MON")

HORIZON = {"hourly": 168, "daily": 7, "weekly": 1}   # one week ahead at each level
CONTEXT_LEN = {"hourly": 15360, "daily": 15360, "weekly": 15360}  # TimesFM-3 maximum (D10); daily/weekly are shorter, so all history is used
SEASONAL_PERIOD = {"hourly": 168, "daily": 7, "weekly": 1}  # for MASE's naive baseline

DEBUG = os.environ.get("TRTIM_DEBUG", "0") == "1"  # TRTIM_DEBUG=1: 2 clients, 2 origins, outputs to outputs/<dataset>/debug/
```

Pick `CONTEXT_LEN` based on the model's documented maximum context. The weekly series is short (~140 points before the test period) — just use all of it.

---

## 7. Step-by-step pipeline

### 7.1 `preprocess.py`
1. Load the raw file.
2. Keep rows from `DATA_START` to `DATA_END`.
3. Fix DST days: March 1–2 am zeros → linear interpolation from neighbouring readings; October 1–2 am → divide by 2.
4. Convert kW → kWh (divide by 4).
5. Drop clients that still have long zero stretches (use `MAX_ZERO_DAY_FRACTION`). Keep all remaining clients (if `N_CLIENTS` is an int, randomly sample that many with `RANDOM_SEED`; DEBUG mode still uses 2).
6. Aggregate by **summing**:
   - hourly = sum of the 4 quarter-hours in each hour,
   - daily = sum of 24 hours,
   - weekly = sum of 7 days, **weeks running Monday 00:00 → Sunday 24:00, labelled by the Monday**. Drop partial weeks at the start and end.
7. **Assert** coherence of the data: hourly sums equal daily values, and daily sums equal weekly values (within floating-point tolerance).
8. Save `data/processed/<dataset>/{hourly,daily,weekly}.parquet` (index = time, columns = clients). Only `load_<dataset>_raw()` is dataset-specific; all later steps are generic (DECISIONS.md D7).

**Preprocessing log:** use a small `record(step, why, **details)` helper that appends a dict to a list, and save it to `outputs/<dataset>/preprocessing_log.json`. Every step logs what it did, why (one sentence, report-ready), and how much it affected (rows/clients before and after, dropped client IDs, DST dates fixed, chosen clients, date ranges). Also write a human-readable `outputs/<dataset>/preprocessing_log.md` version.

### 7.2 `forecast.py`
For **each test origin (Monday)** and **each level**:
- Context = that client's series **strictly before the origin** (the latest `CONTEXT_LEN[level]` points). Earlier test weeks count as known history for later origins — that's correct, not leakage.
- Forecast `HORIZON[level]` steps with TimesFM-3. **Batch all clients together** in one call per (origin, level).
- Record the actual values (`y_true`) for the forecast period from the processed tables.

Save everything in **one long-format "working table"**, `outputs/<dataset>/forecasts.parquet`, with columns:

| column | meaning |
|---|---|
| `client` | client ID |
| `origin` | the Monday the forecast is made from |
| `level` | `hourly` / `daily` / `weekly` |
| `step` | 1..168 / 1..7 / 1 |
| `target_time` | start of the period being forecast |
| `y_true` | actual value (kWh) |
| `method` | `base` for raw TimesFM-3 output |
| `y_hat` | forecast (kWh) |

Requirements:
- **Save progress after each origin** (or skip origins already in the file) so a crash or interrupted job doesn't lose work.
- **Time** the total forecasting run and save it (`outputs/<dataset>/timing.json`).
- Respect `DEBUG` mode (2 clients, 2 origins).
- The model is run **once** per (client, origin, level). Reconciliation never re-runs the model.

### 7.3 `reconcile.py`
For one client and one origin there are **176 forecasts**: 168 hourly + 7 daily + 1 weekly. Stack them in that order into a vector `y_hat` (length 176).

Build the **summing matrix S** (176 × 168), which maps 168 hourly values to all 176 values:
```python
S = np.vstack([
    np.eye(168),                            # rows 0-167: each hour is itself
    np.kron(np.eye(7), np.ones((1, 24))),   # rows 168-174: each day = sum of its 24 hours
    np.ones((1, 168)),                      # row 175: the week = sum of all 168 hours
])
```

Implement three methods. Each returns a coherent vector of length 176:
- **Bottom-up (`bu`)**: `S @ y_hat_hourly` — keep hourly forecasts, recompute daily/weekly as sums.
- **OLS (`ols`)**: `S @ solve(S.T @ S, S.T @ y_hat)` — smallest equal-weight adjustment.
- **Structural WLS (`wls`)**: weights `w = [1]*168 + [24]*7 + [168]` (number of hours each number covers); `S @ solve(S.T @ W_inv @ S, S.T @ W_inv @ y_hat)` with `W_inv = diag(1/w)`. From Athanasopoulos et al. (2017), "Forecasting with temporal hierarchies".

**Do not implement MinT** (it's out of scope). Do **not** clip negative values; instead count how many reconciled values are negative and report it.

Also write a function that applies all three methods to the whole working table (group by client and origin) and appends the results as new rows with `method` = `bu`/`ols`/`wls`. Time this step too.

### 7.4 `tests/test_reconcile.py`
On synthetic random forecasts, check that:
- every method's output is coherent (daily = sum of hours, weekly = sum of days) to ~1e-8,
- bottom-up leaves hourly values unchanged,
- an already-coherent input is returned unchanged by OLS and WLS,
- a hand-worked toy case gives the expected result.

### 7.5 `metrics.py`
- **Gap %** (base forecasts only; uses forecasts, not actual values):
  - hourly → daily: `|sum of 24 hourly forecasts − daily forecast| / daily forecast × 100`, for each day,
  - hourly → weekly and daily → weekly similarly.
- **MAE**: mean of `|y_hat − y_true|`, per level and method.
- **MASE**: MAE divided by the MAE of a seasonal naive forecast (predict the value from `SEASONAL_PERIOD[level]` steps earlier), where the naive MAE (the scale) is computed per client and level on data **before the first test origin**. Compute MASE per client then average.

### 7.6 `run_experiments.py`
Loads `forecasts.parquet`, runs reconciliation, saves the extended working table, computes metrics, and writes to `outputs/<dataset>/tables/` (CSV + markdown):
- **Table A — Accuracy:** rows = level (hourly/daily/weekly), columns = method (base, bu, ols, wls); one table for MAE, one for MASE.
- **Table B — Incoherence (base only):** rows = hourly→daily, hourly→weekly, daily→weekly; columns = mean, median, max gap %. Also confirm gaps are ≈ 0 for all reconciled methods.
- **Per-client table:** MAE per client × level × method (for the optional Experiment 3).
- A short **timing summary:** forecasting time vs reconciliation time.
- The count of negative reconciled values per method.

### 7.7 Notebooks
- **`01_explore_data.ipynb`:** load the processed data; plot one client for one week and one month (show daily and weekly patterns); show which clients/dates had zeros and the DST fix before/after; summary stats of the selected clients.
- **`02_results.ipynb`:** load outputs; display Tables A and B; plot a histogram of gap % (base); bar chart of MAE by method per level; overlay plot of one example week (actual vs base vs reconciled) at hourly and daily levels; per-client improvement scatter. Save figures to `outputs/<dataset>/figures/`.

---

## 8. How to work

1. First, inspect the raw data file and tell me what you found (decimal separator, timestamp convention, column names, DST dates).
2. Build and run `preprocess.py`; show me the log.
3. Write `reconcile.py` and its tests; run the tests.
4. Write `forecast.py`; run it in `DEBUG` mode on CPU and show me a few rows of the output so I can check it before the full run on the GPU server.
5. Write `metrics.py` and `run_experiments.py`; run them on the debug forecasts.
6. Write the notebooks and the README (setup, download instructions, run order, what each output file is).

Pause and check with me after steps 1, 2 and 4. Keep the code simple — if something can be done in a clear 5-line function instead of a clever abstraction, do that.

---

## 9. Project status and working conventions

**Status (2026-11-29):** steps 1–6 are done for UCI (316 clients × 51 origins, about 46 min on one RTX A5000). PR #1 (merged by a teammate) added two more datasets, **M_DENSE** (19 Madrid traffic sensors) and **ERCOT** (8 Texas load zones), each with 52 test origins in 2019, plus **Experiment 3** (`src/experiment3_patterns.py`) run on all three datasets (DECISIONS.md D11–D13). Pick a dataset with `TRTIM_DATASET=<name>` (default `uci_electricity`); the per-dataset settings are in `DATASET_SETTINGS` in `src/config.py`, and the settings block in section 6 shows the UCI values.

**Conventions for Claude:**
- **Ask before taking major decisions.** Propose, get approval, then log the decision in `DECISIONS.md` (next number after D13).
- **Git:** remote `origin` = https://github.com/shourjoac/TR-Tim-Temporal-Reconciliation-for-Time-Series-Foundation-Models (private), branch `main`, pushed over HTTPS with `gh` auth. The repo's git identity is `shourjodev <131592449+shourjoac@users.noreply.github.com>`; don't change it. Commit at milestones; push only when asked.
- **No Claude attribution:** never add `Co-Authored-By: Claude` or "Generated with Claude Code" lines to commits or PRs.
- **Large files:** `outputs/<dataset>/forecasts.parquet` (about 159 MB for UCI) is git-ignored because it exceeds GitHub's 100 MB limit. Recreate it with `forecast.py` + `run_experiments.py`.
- **Environment:** use the project venv, `.venv/bin/python` (see README). The GPUs are shared: `forecast.py` picks the GPU with the most free memory; don't occupy several GPUs.
