"""
make_figures.py - Draw the figures of the project report and print the numbers quoted in its text.

What it does:
    Reads the saved forecasts and processed data of all three datasets and draws
    four figures. It also prints (and saves) the numbers that Section 6.3 of the
    report quotes, so every number in the report can be reproduced from here.

Reads:  data/processed/<dataset>/{hourly,weekly}.parquet
        outputs/<dataset>/forecasts.parquet          (must contain base, bu and wls)
        outputs/<dataset>/tables/per_client_errors.csv
Writes: report/figures/fig_data.pdf       two example weeks of hourly data per dataset
        report/figures/fig_mase.pdf       weekly MASE by method and dataset
        report/figures/fig_change.pdf     predicted vs. actual week-to-week change
        report/figures/fig_weeks.pdf      weekly MASE per test week
        report/figures/change_buckets.csv the numbers behind fig_change.pdf (Table 6 of the report)
        report/figures/per_week.csv       per test week: weekly MASE before/after WLS and the changes
                                          (behind fig_weeks.pdf and the weeks named in Section 6.3)
        report/figures/report_numbers.txt the other numbers quoted in Section 6.3 (share of the
                                          gain explained by week vs. series, top-8-weeks share)

How to run (from the project root, after run_experiments.py for all three datasets):
    .venv/bin/python report/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window is opened
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"

# Datasets in the order used in the report, with the names shown in figures.
DATASETS = {"uci_electricity": "UCI", "m_dense": "M-DENSE", "ercot": "ERCOT"}

# One fixed colour per thing, reused in every figure: the base forecast is always
# blue and the hourly sum (= bottom-up) is always orange.
COLOR = {"base": "#2a78d6", "bu": "#eb6834", "ols": "#1baf7a", "wls": "#eda100"}
INK = "#0b0b0b"      # text
MUTED = "#52514e"    # actual values, secondary text
GRID = "#e4e3df"     # light grid lines

METHOD_LABEL = {"base": "Base", "bu": "Bottom-up", "ols": "OLS", "wls": "WLS"}

# Buckets of the actual week-to-week change (fraction) used in Section 6.3.
# Note: the change is measured against the PREVIOUS week. src/experiment3_patterns.py, the earlier
# exploratory analysis, measures it against the mean of the previous 4 weeks, so its counts differ.
CHANGE_EDGES = [-np.inf, -0.10, -0.03, 0.03, 0.10, np.inf]
CHANGE_LABELS = ["drop\n>10%", "drop\n3-10%", "stable\n±3%", "rise\n3-10%", "rise\n>10%"]

# Column widths of the ICML template, in inches.
FULL_WIDTH = 6.75
COLUMN_WIDTH = 3.25

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed fonts as text so the PDF stays sharp and searchable
})


def load_weekly_cases(dataset: str) -> pd.DataFrame:
    """Build one row per (series, test week) with the weekly forecasts and their errors.

    Args:
        dataset: folder name of the dataset, e.g. "m_dense".

    Returns:
        DataFrame with one row per (client, origin) and the columns
            truth          actual total of the target week
            base, bu, wls  weekly forecast of each method (bu = sum of the 168 hourly forecasts)
            last           actual total of the week before the origin (known when forecasting)
            actual_change  truth / last - 1
            base_change    base / last - 1   (change predicted by the weekly forecast)
            bu_change      bu / last - 1     (change predicted by the hourly forecasts)
            err_base, err_bu, err_wls   absolute error divided by the series' MASE scale
    """
    forecasts = pd.read_parquet(PROJECT_ROOT / "outputs" / dataset / "forecasts.parquet")
    forecasts["client"] = forecasts["client"].astype(str)
    weekly_actuals = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / dataset / "weekly.parquet")
    weekly_actuals.columns = weekly_actuals.columns.astype(str)

    weekly = forecasts[forecasts["level"] == "weekly"]
    cases = weekly.pivot_table(index=["client", "origin"], columns="method", values="y_hat")
    cases["truth"] = weekly[weekly["method"] == "base"].set_index(["client", "origin"])["y_true"]
    cases = cases.reset_index()

    # The week before the origin is the last value the weekly model saw.
    one_week = pd.Timedelta(weeks=1)
    cases["last"] = [weekly_actuals[client].get(origin - one_week, np.nan)
                     for client, origin in zip(cases["client"], cases["origin"])]
    cases["actual_change"] = cases["truth"] / cases["last"] - 1
    cases["base_change"] = cases["base"] / cases["last"] - 1
    cases["bu_change"] = cases["bu"] / cases["last"] - 1

    # Weekly MASE scale: mean absolute week-to-week change before the first test week
    # (the same scale metrics.py uses, so the errors below average to the reported MASE).
    first_origin = cases["origin"].min()
    scale = weekly_actuals[weekly_actuals.index < first_origin].diff().abs().mean()
    for method in ["base", "bu", "wls"]:
        cases[f"err_{method}"] = (cases[method] - cases["truth"]).abs() / cases["client"].map(scale)
    return cases


def change_bucket_table(cases: pd.DataFrame) -> pd.DataFrame:
    """Summarise the weekly cases by how much the target week actually changed.

    Returns one row per bucket with the number of cases, the median actual and
    predicted changes (in %), the weekly MASE before and after WLS, and the share
    of the total WLS gain that falls into the bucket (in %).
    """
    bucket = pd.cut(cases["actual_change"], CHANGE_EDGES, labels=CHANGE_LABELS)
    total_gain = (cases["err_base"] - cases["err_wls"]).sum()
    grouped = cases.groupby(bucket, observed=True)
    return pd.DataFrame({
        "cases": grouped.size(),
        "actual_change_pct": grouped["actual_change"].median() * 100,
        "weekly_forecast_change_pct": grouped["base_change"].median() * 100,
        "hourly_sum_change_pct": grouped["bu_change"].median() * 100,
        "mase_base": grouped["err_base"].mean(),
        "mase_wls": grouped["err_wls"].mean(),
        "share_of_gain_pct": grouped.apply(lambda g: (g["err_base"] - g["err_wls"]).sum()) / total_gain * 100,
    })


def report_numbers(all_cases: dict[str, pd.DataFrame]) -> str:
    """Return, as text, the numbers quoted in Section 6.3 of the report (one block per dataset)."""
    lines = []
    for dataset, cases in all_cases.items():
        gain = cases["err_base"] - cases["err_wls"]
        spread = ((gain - gain.mean()) ** 2).sum()
        # Share of the variation in the gain explained by "which week" vs. "which series".
        explained = {key: ((cases.groupby(key)["err_base"].transform("mean")
                            - cases.groupby(key)["err_wls"].transform("mean") - gain.mean()) ** 2).sum() / spread * 100
                     for key in ["origin", "client"]}
        per_week = gain.groupby(cases["origin"]).mean().sort_values(ascending=False)
        errors = pd.read_csv(PROJECT_ROOT / "outputs" / dataset / "tables" / "per_client_errors.csv")
        weekly = errors[errors["level"] == "weekly"].pivot(index="client", columns="method", values="mase")
        lines.append(f"\n== {DATASETS[dataset]}: {cases['client'].nunique()} series, {cases['origin'].nunique()} test weeks")
        lines.append(f"   weekly MASE base {cases['err_base'].mean():.3f} -> WLS {cases['err_wls'].mean():.3f}")
        lines.append(f"   series where WLS beats base at weekly level: {(weekly['wls'] < weekly['base']).mean() * 100:.0f}%")
        lines.append(f"   variation in gain explained by week {explained['origin']:.0f}%, by series {explained['client']:.0f}%")
        lines.append(f"   top 8 weeks hold {per_week.head(8).sum() / per_week.sum() * 100:.0f}% of the gain; "
              f"{(per_week > 0).sum()} of {len(per_week)} weeks improve")
        lines.append(change_bucket_table(cases).round(2).to_string().replace("\\n", " "))
    return "\n".join(lines) + "\n"


def per_week_table(cases: pd.DataFrame) -> pd.DataFrame:
    """Summarise one dataset per test week (averaged over its series).

    Returns one row per origin with the weekly MASE before and after WLS, the gain,
    and the median actual and predicted change (in %) relative to the previous week.
    Section 6.3 uses it to name the weeks that carry the gain (e.g. Easter and Christmas
    on M-DENSE, August and September on ERCOT); Figure 4 plots its first two columns.
    """
    grouped = cases.groupby("origin")
    table = pd.DataFrame({
        "mase_base": grouped["err_base"].mean(),
        "mase_wls": grouped["err_wls"].mean(),
        "actual_change_pct": grouped["actual_change"].median() * 100,
        "weekly_forecast_change_pct": grouped["base_change"].median() * 100,
        "hourly_sum_change_pct": grouped["bu_change"].median() * 100,
    })
    table.insert(2, "gain", table["mase_base"] - table["mase_wls"])
    return table


def draw_data_examples() -> None:
    """Figure 1: two consecutive weeks of hourly data for one series of each dataset."""
    # A mid-sized series from each dataset, and a quiet fortnight in spring of the test year.
    examples = {"uci_electricity": ("MT_158", "2014-03-03", "kWh"),
                "m_dense": (None, "2019-03-04", "vehicles"),
                "ercot": (None, "2019-03-04", "MWh")}
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 1.55))
    for ax, (dataset, (series, start, unit)) in zip(axes, examples.items()):
        hourly = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / dataset / "hourly.parquet")
        hourly.columns = hourly.columns.astype(str)
        if series is None or series not in hourly.columns:
            # Take the series whose average is the median of the dataset.
            series = hourly.mean().sort_values().index[len(hourly.columns) // 2]
        window = hourly.loc[start:pd.Timestamp(start) + pd.Timedelta(days=14) - pd.Timedelta(hours=1), series]
        ax.plot(np.arange(len(window)) / 24, window.values, color=COLOR["base"], linewidth=0.8)
        ax.set_title(f"{DATASETS[dataset]} ({unit} per hour)", fontsize=8, loc="left")
        ax.set_xticks([0, 7, 14])
        ax.set_xticks(np.arange(0, 15), minor=True)
        ax.set_xlabel("days from Monday 00:00")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIGURES_DIR / "fig_data.pdf")
    plt.close(fig)


def draw_weekly_mase() -> None:
    """Figure 2: weekly MASE of the base forecast and the three reconciliation methods."""
    methods = ["base", "bu", "ols", "wls"]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
    bar_width = 0.19
    for d, dataset in enumerate(DATASETS):
        table = pd.read_csv(PROJECT_ROOT / "outputs" / dataset / "tables" / "table_a_mase.csv", index_col=0)
        for m, method in enumerate(methods):
            value = table.loc["weekly", method]
            x = d + (m - 1.5) * (bar_width + 0.02)
            ax.bar(x, value, width=bar_width, color=COLOR[method], label=METHOD_LABEL[method] if d == 0 else None)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS.values())
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("weekly MASE (lower is better)")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=7,
              handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_mase.pdf")
    plt.close(fig)


def draw_change(all_cases: dict[str, pd.DataFrame]) -> None:
    """Figure 3: actual week-to-week change vs. the change each forecast predicted."""
    series = [("actual_change_pct", "Actual", MUTED),
              ("weekly_forecast_change_pct", "Weekly forecast", COLOR["base"]),
              ("hourly_sum_change_pct", "Sum of hourly forecasts", COLOR["bu"])]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.0), sharey=True)
    bar_width = 0.26
    for ax, (dataset, cases) in zip(axes, all_cases.items()):
        table = change_bucket_table(cases)
        positions = np.arange(len(table))
        for s, (column, label, color) in enumerate(series):
            ax.bar(positions + (s - 1) * (bar_width + 0.02), table[column], width=bar_width, color=color, label=label)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_xticks(positions)
        ax.set_xticklabels(table.index, fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        ax.set_title(DATASETS[dataset], fontsize=8, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("median change vs.\nprevious week (%)")
    axes[1].set_xlabel("actual change of the target week")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=7, handlelength=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
    fig.savefig(FIGURES_DIR / "fig_change.pdf")
    plt.close(fig)


def draw_weeks(all_cases: dict[str, pd.DataFrame]) -> None:
    """Figure 4: weekly MASE of every test week, before and after WLS."""
    fig, axes = plt.subplots(3, 1, figsize=(FULL_WIDTH, 3.7))
    for ax, (dataset, cases) in zip(axes, all_cases.items()):
        per_week = cases.groupby("origin")[["err_base", "err_wls"]].mean()
        ax.plot(per_week.index, per_week["err_base"], color=COLOR["base"], linewidth=1.2, marker="o", markersize=2.5, label="Base")
        ax.plot(per_week.index, per_week["err_wls"], color=COLOR["wls"], linewidth=1.2, marker="o", markersize=2.5, label="WLS")
        ax.set_title(f"{DATASETS[dataset]} ({per_week.index[0].year if dataset == 'uci_electricity' else 2019})", fontsize=8, loc="left")
        ax.set_ylabel("weekly MASE")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    axes[0].legend(ncol=2, loc="upper right", fontsize=7)
    axes[-1].set_xlabel("Monday of the forecast week")
    fig.tight_layout(h_pad=0.8)
    fig.savefig(FIGURES_DIR / "fig_weeks.pdf")
    plt.close(fig)


def main() -> None:
    """Draw all figures and print the numbers quoted in the report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    all_cases = {dataset: load_weekly_cases(dataset) for dataset in DATASETS}
    numbers = report_numbers(all_cases)
    print(numbers)
    (FIGURES_DIR / "report_numbers.txt").write_text(numbers)

    buckets = pd.concat({DATASETS[d]: change_bucket_table(c) for d, c in all_cases.items()}, names=["dataset", "bucket"])
    buckets.index = buckets.index.set_levels(buckets.index.levels[1].str.replace("\n", " "), level=1)
    buckets.round(3).to_csv(FIGURES_DIR / "change_buckets.csv")

    per_week = pd.concat({DATASETS[d]: per_week_table(c) for d, c in all_cases.items()}, names=["dataset", "origin"])
    per_week.round(3).to_csv(FIGURES_DIR / "per_week.csv")

    draw_data_examples()
    draw_weekly_mase()
    draw_change(all_cases)
    draw_weeks(all_cases)
    print(f"\nFigures written to {FIGURES_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
