# TR-Tim: Temporal Reconciliation for TimesFM-3 Forecasts

We forecast electricity use with Google's **TimesFM-3** (zero-shot: no training) at three time resolutions,
**hourly** (168 h ahead), **daily** (7 days) and **weekly** (1 week), each one made **separately**. The three
forecasts then usually don't add up (e.g. 24 hourly forecasts for Monday ≠ the daily forecast for Monday).
This is **temporal incoherence**. We measure it, then fix it with cheap **reconciliation** methods
(bottom-up, OLS, structural WLS) and test whether accuracy improves.

- **Experiment 1:** how incoherent are the base forecasts? (gap % between levels)
- **Experiment 2:** does reconciliation improve MAE / MASE?
- **Experiment 3 (optional):** when does reconciliation help or hurt? (uses only saved outputs)

Every design choice and its reason is logged in **[DECISIONS.md](DECISIONS.md)**, which you can copy from for the report.

---

## 1. Setup (reproducible environment)

Tested with Python 3.10.12 on Linux, with an NVIDIA RTX A5000 (CUDA driver 13.0). Exact package versions are pinned in `requirements.txt`.

```bash
git clone <this repo> tr-tim && cd tr-tim

# Create the project virtual environment in .venv/
# Option A (fast): uv (https://docs.astral.sh/uv/)
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python -r requirements.txt
# Option B: plain pip
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Check: should print the torch version and True if a GPU is usable
.venv/bin/python -c "import torch, timesfm3; print(torch.__version__, torch.cuda.is_available())"
```

The TimesFM-3 weights (`google/timesfm-3.0-pytorch`, about 1 GB) are downloaded from Hugging Face automatically on the first run
and cached in `~/.cache/huggingface/`. Note that the TimesFM-3.0 **weights are licensed for non-commercial use only**, which fits a course project.

*Optional (reference only):* the official TimesFM repo is cloned into `external/timesfm` (git-ignored) to read its docs:
`git clone --depth 1 https://github.com/google-research/timesfm.git external/timesfm`. Its agent skill is copied into `.claude/skills/`.

## 2. Get the data

UCI **ElectricityLoadDiagrams20112014** (CC BY 4.0): <https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014>

```bash
mkdir -p data/raw/download
curl -L -o data/raw/download/electricity.zip \
  "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
unzip -o data/raw/download/electricity.zip LD2011_2014.txt -d data/raw/
```

Result: `data/raw/LD2011_2014.txt` (about 711 MB). What we verified about the file:
- `;` separators and **decimal commas**; first column = timestamp, then 370 clients `MT_001`…`MT_370`;
- 15-minute readings in **kW**, 140,256 rows, from `2011-01-01 00:15` to `2015-01-01 00:00`.
  Each timestamp marks the **end** of its 15-minute interval;
- DST days: March 2012-03-25, 2013-03-31, 2014-03-30 (zeros) and October 2012-10-28, 2013-10-27, 2014-10-26 (doubled),
  affecting the rows stamped 01:00–01:45.

### Two more datasets (optional): M_DENSE and ERCOT

Both come from the Hugging Face collection [`autogluon/fev_datasets`](https://huggingface.co/datasets/autogluon/fev_datasets)
and are held out from TimesFM-3's pretraining data (DECISIONS.md D11).

```bash
mkdir -p data/raw/m_dense data/raw/ercot
HF=https://huggingface.co/datasets/autogluon/fev_datasets/resolve/main
curl -L -o data/raw/m_dense/M_DENSE_1H.parquet "$HF/M_DENSE/1H/train-00000-of-00001.parquet"   # 2 MB
curl -L -o data/raw/ercot/ercot_1H.parquet     "$HF/ercot/1H/train-00000-of-00001.parquet"     # 13 MB
```

- **M_DENSE:** traffic intensity (vehicles per hour) of 30 sensors in Madrid, hourly, 2018-2019.
- **ERCOT:** load (MW) of the 8 Texas weather zones, hourly, 2004-2021; we use 2017-2019.

## 3. Run everything, in order

All commands run from the project root. All settings are in `src/config.py`.

| # | Command | Time | What it does |
|---|---|---|---|
| 1 | `.venv/bin/python src/preprocess.py` | ~15 s, CPU | raw file → cleaned hourly/daily/weekly tables + preprocessing log |
| 2 | `.venv/bin/python -m pytest tests -v` | ~20 s | checks the reconciliation code on synthetic data |
| 3 | `TRTIM_DEBUG=1 .venv/bin/python src/forecast.py` | ~1 min, CPU ok | quick test run: 2 clients × 2 origins (writes to `outputs/.../debug/`) |
| 4 | `.venv/bin/python src/forecast.py` | **~45 min on one A5000** | TimesFM-3 base forecasts: 316 clients × 51 origins × 3 levels |
| 5 | `.venv/bin/python src/run_experiments.py` | ~1 min, CPU | reconciliation + all metrics and tables |
| 6 | open `notebooks/01_explore_data.ipynb`, `notebooks/02_results.ipynb` | – | data exploration; results tables and figures |
| 7 | `.venv/bin/python src/experiment3_patterns.py` | ~1 min, CPU | Experiment 3, exploratory: which series and weeks gain from reconciliation |
| 8 | `.venv/bin/python report/make_figures.py` | ~1 min, CPU | figures and Section 6.3 numbers of the report (needs steps 1, 4, 5 for all three datasets) |

Notes:
- **Other datasets:** every command above works on UCI by default. Put `TRTIM_DATASET=m_dense` or `TRTIM_DATASET=ercot`
  in front to run it on another dataset, e.g. `TRTIM_DATASET=m_dense .venv/bin/python src/preprocess.py`.
  Each dataset reads and writes its own folders (`data/processed/<DATASET>/`, `outputs/<DATASET>/`).
  All three datasets have been run in full; their tables are in `outputs/<DATASET>/tables/`.
  On a laptop CPU the forecasting step takes about 7 minutes for M_DENSE and 4 minutes for ERCOT.
- **GPU choice:** `forecast.py` uses the GPU with the most free memory (it needs about 3 GB). To force one: `CUDA_VISIBLE_DEVICES=3 .venv/bin/python src/forecast.py`. Without a GPU it runs on CPU (much slower for the full run).
- **Long runs:** use `nohup .venv/bin/python src/forecast.py > outputs/uci_electricity/forecast_run.log 2>&1 &`. Progress is saved after every origin. If the run stops, just start it again and it skips the origins that are already done.
- **Debug mode** is switched on with the environment variable `TRTIM_DEBUG=1` (works for `forecast.py`, `run_experiments.py` and `02_results.ipynb`).
  Debug outputs go to `outputs/uci_electricity/debug/`, so they never mix with the full run.
- Run notebooks with the project environment, e.g. `.venv/bin/jupyter lab`, or non-interactively:
  `cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_results.ipynb`.

### Experiment 3 and the report figures

Two scripts analyse *when* reconciliation helps. Both only read saved outputs; neither runs the model.

| Script | Role | "Change of a week" is measured against | Writes |
|---|---|---|---|
| `src/experiment3_patterns.py` | first, exploratory pass: series features, gap size, error direction, unusual weeks | the mean of the previous **4 weeks** | `outputs/experiment3/` |
| `report/make_figures.py` | everything the report uses: Figures 1-4, Table 6 and the numbers quoted in Section 6.3 | the **previous week** | `report/figures/` |

Because the two scripts use a different reference, their case counts differ (e.g. UCI weeks with a drop of more than 10%: 1,244 vs 815). The report uses the previous-week definition throughout, so **`report/make_figures.py` is the script to run to reproduce the report**:

- `report/figures/fig_data.pdf`, `fig_change.pdf`, `fig_mase.pdf`, `fig_weeks.pdf`: Figures 1-4.
- `report/figures/change_buckets.csv`: Table 6 (and the bars of Figure 2).
- `report/figures/per_week.csv`: one row per test week (weekly MASE before and after WLS, actual and predicted change); behind Figure 4 and the weeks named in Section 6.3.
- `report/figures/report_numbers.txt`: share of the gain explained by week vs. series, share held by the 8 best weeks, share of series that WLS improves.

It needs `outputs/<DATASET>/forecasts.parquet` for all three datasets. That file is git-ignored (about 100 MB for UCI), so run steps 1, 4 and 5 for each dataset first.

## 4. Experimental set-up (summary)

| Setting | Value | Why (see DECISIONS.md) |
|---|---|---|
| Data period | 2012-01-01 … 2014-12-31 | 2011 has placeholder zeros for late-joining clients (D3) |
| Clients | all 316 with ≤ 1% zero days (out of 370) | more reliable averages, more variety for Exp. 3 (D1, D9) |
| Test origins | 51 Mondays, 2014-01-06 … 2014-12-22 | rolling origin over a whole year, every season (D2) |
| Horizons | 168 hours / 7 days / 1 week | one week ahead at each level |
| Model | TimesFM-3.0 (`google/timesfm-3.0-pytorch`), univariate, zero-shot | – |
| Context | latest ≤ 15,360 points before the origin (the model maximum); daily/weekly use all history | D10 |
| **Point forecast** | **the median (0.5 quantile)** of TimesFM-3's output | the model's own point forecast |
| Inference flags | `use_symmetric_averaging=True`, `make_positive=True` (Google's benchmark settings) | D10 |
| Reconciliation | bottom-up, OLS, structural WLS (weights = hours covered: 1 / 24 / 168) | Athanasopoulos et al. (2017) |
| Metrics | gap % (forecasts only), MAE (kWh), MASE (scale = seasonal-naive "same time last week" MAE on 2012–2013) | D4 |

### The three datasets

| Dataset (`TRTIM_DATASET`) | Series | History before the first origin | Test origins | Dataset-specific cleaning |
|---|---|---|---|---|
| `uci_electricity` (default) | 316 clients | 2012-2013 (2 years) | 51 Mondays of 2014 | DST fixes, kW to kWh, zero-day filter (D3, D8, D9) |
| `m_dense` | 19 sensors (11 of 30 dropped) | 2018 (1 year) | 52 Mondays, 2018-12-31 to 2019-12-23 | drop sensors with filled-in outages (D12) |
| `ercot` | 8 weather zones | 2017-2018 (2 years) | 52 Mondays, 2018-12-31 to 2019-12-23 | end-stamps to start-stamps, spring DST hour, one bad hour (D13) |

All other settings (horizons, model, reconciliation methods, metrics) are the same for every dataset.

## 5. Repository layout and output files

```
tr-tim/
├── README.md, DECISIONS.md, CLAUDE.md (project spec), requirements.txt
├── src/
│   ├── config.py           all settings in one place
│   ├── preprocess.py       raw file -> cleaned tables + log (only load_uci_raw() is dataset-specific)
│   ├── forecast.py         TimesFM-3 -> working table of base forecasts
│   ├── reconcile.py        bottom-up, OLS, structural WLS
│   ├── metrics.py          gap %, MAE, MASE
│   ├── run_experiments.py  reconciliation + metrics -> tables
│   └── experiment3_patterns.py  Experiment 3, exploratory pattern analysis
├── report/
│   ├── main.tex            the project report (ICML 2021 format)
│   ├── make_figures.py     figures and Section 6.3 numbers of the report
│   └── figures/            Figures 1-4 (PDF), change_buckets.csv, per_week.csv, report_numbers.txt
├── tests/test_reconcile.py, tests/test_preprocess.py
├── notebooks/01_explore_data.ipynb, 02_results.ipynb
├── data/                   (git-ignored)
│   ├── raw/LD2011_2014.txt, raw/m_dense/M_DENSE_1H.parquet, raw/ercot/ercot_1H.parquet
│   └── processed/uci_electricity/{hourly,daily,weekly}.parquet   index = period start, columns = clients, kWh
└── outputs/uci_electricity/
    ├── preprocessing_log.json / .md   every cleaning step: what, why and how much it changed
    ├── forecasts.parquet              the working table (git-ignored, ~100 MB), see below
    ├── timing.json                    forecasting time (total, per origin, model load) and reconciliation time
    ├── forecast_run.log               console output of the full forecasting run
    ├── tables/
    │   ├── table_a_mae.csv/.md        Table A1: MAE by level × method
    │   ├── table_a_mase.csv/.md       Table A2: MASE by level × method
    │   ├── table_b_gap_base.csv/.md   Table B: mean / median / max gap % of base forecasts
    │   ├── table_b_gap_reconciled_max.csv/.md   check that reconciled gaps are ≈ 0
    │   ├── per_client_errors.csv      MAE and MASE per client × level × method (Experiment 3)
    │   ├── negative_counts.csv/.md    negative forecasts per method (not clipped)
    │   └── timing.csv/.md             forecasting vs reconciliation time
    ├── figures/                       PNGs from both notebooks
    └── debug/                         the same files for a TRTIM_DEBUG=1 run
```

**The working table** (`forecasts.parquet`) is in long format, with one row per forecast:

| column | meaning |
|---|---|
| `client` | client ID (`MT_001` …) |
| `origin` | the Monday 00:00 the forecast is made from |
| `level` | `hourly` / `daily` / `weekly` |
| `step` | 1..168 / 1..7 / 1: how many periods ahead |
| `target_time` | start of the period being forecast |
| `y_true` | actual value (kWh) |
| `method` | `base` (raw TimesFM-3), `bu`, `ols`, `wls` (reconciled) |
| `y_hat` | forecast (kWh) |

## 6. Adding another dataset

Write a `load_<name>_raw()` function in `src/preprocess.py` that returns an **hourly** table (index = start of each hour,
one column per series, values in a unit that can be summed, e.g. kWh), add a branch for it in `load_hourly()`, and add an entry
with its file, date range and test origins to `DATASET_SETTINGS` in `src/config.py`. Then run with `TRTIM_DATASET=<name>`.
`load_m_dense_raw()` and `load_ercot_raw()` are short examples. Every later step is generic,
and outputs go to `data/processed/<DATASET>/` and `outputs/<DATASET>/` (DECISIONS.md D7).

## References

- Das, Kong, Sen, Zhou (2024). *A decoder-only foundation model for time-series forecasting.* ICML. Code: <https://github.com/google-research/timesfm>
- Athanasopoulos, Hyndman, Kourentzes, Petropoulos (2017). *Forecasting with temporal hierarchies.* European Journal of Operational Research 262(1).
- Trindade, A. (2015). *ElectricityLoadDiagrams20112014.* UCI Machine Learning Repository. <https://doi.org/10.24432/C58C86>
