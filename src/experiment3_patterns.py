"""
experiment3_patterns.py - Experiment 3: when does reconciliation help or hurt?

What it does:
    Uses only saved outputs (no model runs) for every dataset that has them, and
    looks for patterns at two levels of detail:

    A. Per series (one row per client / sensor / zone):
         - features of the series, measured on the history BEFORE the first test
           origin (size, noise, regularity, trend), so they are known in advance;
         - how good the base forecasts are at each level (MASE);
         - gain % of each method at each level = (1 - MASE_method / MASE_base) x 100.
           Positive = reconciliation helped.

    B. Per series and week (one row per client and test origin), weekly level only:
         - err_weekly      error of the direct weekly base forecast, in % of the actual week
         - err_hourly_sum  error of the SUM of the 168 hourly base forecasts, same unit
         - gap             |err_hourly_sum - err_weekly|: how much the two disagree
         - opposite_sign   True if one is too high and the other too low
         - gain_weekly     |err_weekly| - |err of the WLS weekly value|  (positive = WLS helped)
         - gain_hourly     hourly MAE base - hourly MAE WLS, in % of the mean actual hour
         - last_week_change    the week BEFORE the origin vs the mean of the 4 weeks before it
                               (known when forecasting: was last week unusual?)
         - target_week_change  the week being forecast vs the mean of the 4 weeks before it
                               (not known when forecasting: is the coming week unusual, e.g. a holiday?)

Reads (for each dataset in config.DATASET_SETTINGS that has them):
    data/processed/<dataset>/hourly.parquet, daily.parquet, weekly.parquet
    outputs/<dataset>/tables/per_client_errors.csv
    outputs/<dataset>/forecasts.parquet
Writes:
    outputs/experiment3/series_patterns.csv   table A, all datasets
    outputs/experiment3/week_patterns.csv     table B, all datasets
    outputs/experiment3/summary.md            the numbers quoted in the report
    outputs/experiment3/patterns.png          one row of three plots per dataset
    outputs/experiment3/unusual_weeks.png     gap and gain in ordinary vs unusual weeks

How to run (from the project root, takes a few seconds):
    .venv/bin/python src/experiment3_patterns.py

Note: the UCI working table (forecasts.parquet, ~100 MB) is not in git. Part B
uses whatever origins are in the local file; summary.md states how many.
"""

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from reconcile import reconcile_working_table

OUTPUT_DIR = config.PROJECT_ROOT / "outputs" / "experiment3"
LEVELS = ["hourly", "daily", "weekly"]
METHODS = ["bu", "ols", "wls"]

# Features of a series that are known before the test period (part A).
FEATURES = {
    "log_size": "log10 of the mean hourly value (how big the series is)",
    "week_noise": "mean |change from one week to the next| / mean week (how unstable the weekly total is)",
    "hour_noise": "mean |change from the same hour last week| / mean hour (how unstable the hourly shape is)",
    "profile_r2": "share of hourly variance explained by the average week (how regular the weekly shape is)",
    "trend": "mean of the last year of history / mean of the year before - 1 (growth)",
    "season_swing": "(highest - lowest 13-week average) / mean week (how much the level moves over the year)",
    "dip_weeks": "share of weeks more than 20% below the median of their neighbours (holidays, closures, outages)",
}

# Buckets for "how unusual is a week compared with the 4 weeks before it".
CHANGE_BINS = [-np.inf, -0.10, -0.03, 0.03, 0.10, np.inf]
CHANGE_LABELS = ["drop >10%", "drop 3-10%", "stable +-3%", "rise 3-10%", "rise >10%"]


def rank_correlation(a: pd.Series, b: pd.Series) -> float:
    """
    Spearman rank correlation of two series (-1..1), computed without scipy.

    Ranks are used instead of raw values so that a few extreme series cannot
    dominate, and so that any steadily rising relation counts, not only a straight line.
    """
    return float(a.rank().corr(b.rank()))


def series_features(tables: dict[str, pd.DataFrame], first_origin: pd.Timestamp) -> pd.DataFrame:
    """
    Describe every series using only its history before the first test origin.

    Args:
        tables: dict level -> processed table (index = period start, columns = series).
        first_origin: first test Monday; later data is not used.

    Returns:
        DataFrame, index = series ID, one column per entry of FEATURES.
    """
    hourly = tables["hourly"].loc[tables["hourly"].index < first_origin]
    weekly = tables["weekly"].loc[tables["weekly"].index < first_origin]

    features = pd.DataFrame(index=hourly.columns)
    features["log_size"] = np.log10(hourly.mean())
    features["week_noise"] = weekly.diff().abs().mean() / weekly.mean()
    features["hour_noise"] = hourly.diff(config.HOURS_PER_WEEK).abs().mean() / hourly.mean()

    # The "average week": mean value of each of the 168 hours of the week.
    hour_of_week = hourly.index.dayofweek * config.HOURS_PER_DAY + hourly.index.hour
    average_week = hourly.groupby(hour_of_week).transform("mean")
    features["profile_r2"] = 1 - ((hourly - average_week) ** 2).sum() / ((hourly - hourly.mean()) ** 2).sum()

    # Year-over-year growth; with less than two years of history, compare the two halves instead.
    half = min(52, len(weekly) // 2)
    features["trend"] = weekly.iloc[-half:].mean() / weekly.iloc[-2 * half:-half].mean() - 1

    quarter_average = weekly.rolling(13, center=True, min_periods=6).mean()
    features["season_swing"] = (quarter_average.max() - quarter_average.min()) / weekly.mean()
    neighbours = weekly.rolling(9, center=True, min_periods=5).median()
    features["dip_weeks"] = (weekly / neighbours < 0.8).mean()
    return features


def series_table(dataset: str, tables: dict[str, pd.DataFrame], first_origin: pd.Timestamp) -> pd.DataFrame:
    """
    Part A: one row per series with its features, base MASE and gain % per method and level.

    Args:
        dataset: dataset name (a key of config.DATASET_SETTINGS).
        tables: processed tables of that dataset.
        first_origin: first test Monday.

    Returns:
        DataFrame indexed by series ID.
    """
    errors = pd.read_csv(config.PROJECT_ROOT / "outputs" / dataset / "tables" / "per_client_errors.csv",
                         dtype={"client": str})
    mase = errors.pivot_table(index="client", columns=["level", "method"], values="mase")

    table = series_features(tables, first_origin)
    table.index = table.index.astype(str)
    for level in LEVELS:
        table[f"base_mase_{level}"] = mase[(level, "base")]
        for method in METHODS:
            table[f"gain_{method}_{level}"] = (1 - mase[(level, method)] / mase[(level, "base")]) * 100
    # > 1 means the direct weekly forecast is the weak one compared with the hourly forecast.
    table["weekly_vs_hourly_mase"] = table["base_mase_weekly"] / table["base_mase_hourly"]
    table.insert(0, "dataset", dataset)
    return table


def week_table(dataset: str, weekly_actuals: pd.DataFrame) -> pd.DataFrame:
    """
    Part B: one row per series and test origin, comparing the weekly forecasts (see file header).

    Args:
        dataset: dataset name.
        weekly_actuals: processed weekly table (index = Monday, columns = series).

    Returns:
        DataFrame indexed by (client, origin). Rows whose actual week is 0 are dropped
        (percentages are undefined there).
    """
    forecasts = pd.read_parquet(config.PROJECT_ROOT / "outputs" / dataset / "forecasts.parquet")
    if "wls" not in set(forecasts["method"]):
        forecasts = reconcile_working_table(forecasts)  # the local file only has base forecasts
    key = ["client", "origin"]

    weekly = forecasts[forecasts["level"] == "weekly"]
    actual_week = weekly[weekly["method"] == "base"].set_index(key)["y_true"]
    weekly_hat = weekly.pivot_table(index=key, columns="method", values="y_hat")
    base = forecasts[forecasts["method"] == "base"]
    hourly_sum = base[base["level"] == "hourly"].groupby(key)["y_hat"].sum()

    rows = pd.DataFrame({
        "err_weekly": (weekly_hat["base"] - actual_week) / actual_week * 100,
        "err_hourly_sum": (hourly_sum - actual_week) / actual_week * 100,
        "err_wls": (weekly_hat["wls"] - actual_week) / actual_week * 100,
    })
    rows["gap"] = (rows["err_hourly_sum"] - rows["err_weekly"]).abs()
    rows["opposite_sign"] = np.sign(rows["err_weekly"]) != np.sign(rows["err_hourly_sum"])
    rows["hourly_sum_better"] = rows["err_hourly_sum"].abs() < rows["err_weekly"].abs()
    rows["gain_weekly"] = rows["err_weekly"].abs() - rows["err_wls"].abs()

    # Effect on the hourly forecasts of the same week, in % of the mean actual hour.
    hourly = forecasts[forecasts["level"] == "hourly"]
    hourly_mae = hourly.assign(abs_error=(hourly["y_hat"] - hourly["y_true"]).abs()).pivot_table(
        index=key, columns="method", values="abs_error", aggfunc="mean")
    rows["gain_hourly"] = (hourly_mae["base"] - hourly_mae["wls"]) / (actual_week / config.HOURS_PER_WEEK) * 100

    # How unusual was each week compared with the mean of the 4 weeks before it?
    weekly_actuals = weekly_actuals.rename(columns=str)
    change = weekly_actuals / weekly_actuals.shift(1).rolling(4).mean() - 1
    clients = rows.index.get_level_values("client").astype(str)
    origins = rows.index.get_level_values("origin")
    one_week = pd.Timedelta(weeks=1)
    rows["last_week_change"] = [change[c].get(o - one_week, np.nan) for c, o in zip(clients, origins)]
    rows["target_week_change"] = [change[c].get(o, np.nan) for c, o in zip(clients, origins)]

    rows = rows.replace([np.inf, -np.inf], np.nan).dropna()
    rows.insert(0, "dataset", dataset)
    return rows


def split_summary(rows: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """
    Summarise part B for groups of rows (e.g. small gap vs large gap).

    Args:
        rows: output of week_table().
        by: group label of every row (same index as rows).

    Returns:
        DataFrame, one row per group: number of cases, % of cases in which WLS
        improved the weekly forecast, and the mean weekly and hourly gains.
    """
    grouped = rows.groupby(by, observed=True)
    return pd.DataFrame({
        "cases": grouped.size(),
        "median_gap": grouped["gap"].median(),
        "bias_weekly": grouped["err_weekly"].mean(),          # + = weekly forecast too high on average
        "bias_hourly_sum": grouped["err_hourly_sum"].mean(),
        "wls_helps_pct": grouped["gain_weekly"].apply(lambda g: (g > 0).mean() * 100),
        "mean_gain_weekly": grouped["gain_weekly"].mean(),
        "mean_gain_hourly": grouped["gain_hourly"].mean(),
    })


def to_markdown(table: pd.DataFrame, digits: int = 2) -> str:
    """Format a DataFrame as a markdown table (index becomes the first column)."""
    table = table.reset_index()
    lines = ["| " + " | ".join(str(c) for c in table.columns) + " |", "|" + "---|" * len(table.columns)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Build both tables for every dataset with saved outputs, then write the summary and the figure."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_series, all_weeks, text = [], [], ["# Experiment 3: when does reconciliation help?", ""]

    datasets = [name for name in config.DATASET_SETTINGS
                if (config.PROJECT_ROOT / "outputs" / name / "forecasts.parquet").exists()]
    figure, axes = plt.subplots(len(datasets), 3, figsize=(15, 4.2 * len(datasets)), squeeze=False)
    figure2, axes2 = plt.subplots(2, len(datasets), figsize=(5.2 * len(datasets), 8), squeeze=False)

    for row_number, dataset in enumerate(datasets):
        first_origin = pd.Timestamp(config.DATASET_SETTINGS[dataset]["first_origin"])
        tables = {level: pd.read_parquet(config.PROJECT_ROOT / "data" / "processed" / dataset / f"{level}.parquet")
                  for level in LEVELS}
        series = series_table(dataset, tables, first_origin)
        weeks = week_table(dataset, tables["weekly"])
        # Mean gap of each series over its test weeks, to relate gaps to series features.
        series["mean_gap"] = weeks.groupby(level="client")["gap"].mean().rename(index=str)
        all_series.append(series)
        all_weeks.append(weeks)
        n_origins = weeks.index.get_level_values("origin").nunique()

        text += [f"## {dataset}", "",
                 f"{len(series)} series; part B uses {len(weeks)} series-weeks from {n_origins} test origins.", ""]

        # --- A: which series features go with a larger gain? -------------------
        names = list(FEATURES) + ["base_mase_hourly", "base_mase_weekly", "weekly_vs_hourly_mase"]
        correlations = pd.DataFrame({
            f"gain_wls_{level}": [rank_correlation(series[name], series[f"gain_wls_{level}"]) for name in names]
            for level in ["weekly", "daily", "hourly"]
        }, index=pd.Index(names, name="feature"))
        correlations["mean_gap"] = [rank_correlation(series[name], series["mean_gap"]) for name in names]
        correlations["weekly_vs_hourly_mase"] = [rank_correlation(series[name], series["weekly_vs_hourly_mase"])
                                                 for name in names]
        text += ["**A. Rank correlation of series features with the WLS gain %, the mean gap, and how weak "
                 "the weekly forecast is** (-1..1; near 0 = no relation)", "", to_markdown(correlations)]

        # --- B: which weeks gain? ------------------------------------------------
        gap_group = pd.qcut(weeks["gap"], 4, labels=["Q1 smallest gap", "Q2", "Q3", "Q4 largest gap"])
        sign_group = weeks["opposite_sign"].map({False: "same sign", True: "opposite sign"})
        better_group = weeks["hourly_sum_better"].map({True: "hourly sum more accurate", False: "weekly more accurate"})
        text += ["**B1. By size of the gap between the hourly sum and the weekly forecast**", "",
                 to_markdown(split_summary(weeks, gap_group)),
                 "**B2. By whether the two base forecasts err in the same direction**", "",
                 to_markdown(split_summary(weeks, sign_group)),
                 "**B3. By which base forecast was closer to the actual week**", "",
                 to_markdown(split_summary(weeks, better_group))]
        last_group = pd.cut(weeks["last_week_change"], CHANGE_BINS, labels=CHANGE_LABELS)
        target_group = pd.cut(weeks["target_week_change"], CHANGE_BINS, labels=CHANGE_LABELS)
        by_last, by_target = split_summary(weeks, last_group), split_summary(weeks, target_group)
        text += ["**B4. By how unusual the LAST week before the origin was** (known when forecasting)", "",
                 to_markdown(by_last),
                 "**B5. By how unusual the TARGET week turned out to be** (not known when forecasting)", "",
                 to_markdown(by_target)]

        top, bottom = axes2[0, row_number], axes2[1, row_number]
        top.bar(by_last.index.astype(str), by_last["median_gap"], color="#7a5195")
        top.set_title(f"{dataset}: gap after an unusual LAST week")
        top.set_ylabel("median gap (% of the actual week)")
        top.tick_params(axis="x", labelsize=8, rotation=20)
        bottom.bar(by_target.index.astype(str), by_target["mean_gain_weekly"], color="#4878a8", label="weekly")
        bottom.bar(by_target.index.astype(str), by_target["mean_gain_hourly"], color="#d1605e", width=0.4, label="hourly")
        bottom.axhline(0, color="#333", linewidth=0.8)
        bottom.set_title("WLS gain by how unusual the TARGET week is")
        bottom.set_ylabel("mean gain (% points of error)")
        bottom.tick_params(axis="x", labelsize=8, rotation=20)
        bottom.legend()

        # --- plots -----------------------------------------------------------------
        left, middle, right = axes[row_number]
        by_gap = split_summary(weeks, gap_group)
        left.bar(by_gap.index.astype(str), by_gap["mean_gain_weekly"], color="#4878a8", label="weekly")
        left.bar(by_gap.index.astype(str), by_gap["mean_gain_hourly"], color="#d1605e", width=0.4, label="hourly")
        left.axhline(0, color="#333", linewidth=0.8)
        left.set_title(f"{dataset}: WLS gain by gap size")
        left.set_ylabel("mean gain (% points of error)")
        left.tick_params(axis="x", labelsize=8)
        left.legend()

        by_better = split_summary(weeks, better_group)
        middle.bar(by_better.index.astype(str), by_better["mean_gain_weekly"], color="#4878a8", label="weekly")
        middle.bar(by_better.index.astype(str), by_better["mean_gain_hourly"], color="#d1605e", width=0.4, label="hourly")
        middle.axhline(0, color="#333", linewidth=0.8)
        middle.set_title("WLS gain by which base forecast was better")
        middle.tick_params(axis="x", labelsize=8)
        middle.legend()

        right.scatter(series["weekly_vs_hourly_mase"], series["gain_wls_weekly"], s=14, color="#4878a8", alpha=0.6)
        right.axhline(0, color="#333", linewidth=0.8)
        right.set_title("Per series: weekly gain vs how weak the weekly forecast is")
        right.set_xlabel("base weekly MASE / base hourly MASE")
        right.set_ylabel("WLS gain at weekly level (%)")

    pd.concat(all_series).to_csv(OUTPUT_DIR / "series_patterns.csv")
    pd.concat(all_weeks).to_csv(OUTPUT_DIR / "week_patterns.csv")
    text += ["## Feature definitions", ""] + [f"- **{name}:** {meaning}" for name, meaning in FEATURES.items()]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(text) + "\n")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "patterns.png", dpi=110)
    figure2.tight_layout()
    figure2.savefig(OUTPUT_DIR / "unusual_weeks.png", dpi=110)
    print(f"Datasets analysed: {datasets}")
    print(f"Written to {OUTPUT_DIR.relative_to(config.PROJECT_ROOT)}: series_patterns.csv, week_patterns.csv, summary.md, patterns.png, unusual_weeks.png")


if __name__ == "__main__":
    main()
