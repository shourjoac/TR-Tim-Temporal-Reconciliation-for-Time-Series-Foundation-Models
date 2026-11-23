"""
test_reconcile.py - Checks of the reconciliation methods on synthetic data.

What it checks:
    - every method returns coherent forecasts (days = sum of hours, week = sum of days),
    - bottom-up leaves the hourly forecasts unchanged,
    - OLS and WLS return an already-coherent input unchanged,
    - a small hand-worked example gives exactly the expected numbers,
    - reconcile_working_table() adds the right rows to a tiny working table.

Reads/writes: nothing (all data is generated in the tests).

How to run (from the project root):
    .venv/bin/python -m pytest tests -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make `import reconcile` work when pytest is run from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reconcile import (  # noqa: E402
    build_summing_matrix,
    count_negative,
    reconcile_bu,
    reconcile_ols,
    reconcile_wls,
    reconcile_working_table,
    structural_weights,
)

S = build_summing_matrix()  # full size: 176 x 168
ALL_METHODS = [reconcile_bu, reconcile_ols, reconcile_wls]
rng = np.random.default_rng(0)


def is_coherent(y: np.ndarray, tol: float = 1e-8) -> bool:
    """True if the daily values equal the sums of their 24 hours and the week equals the sum of the days."""
    hours, days, week = y[:168], y[168:175], y[175]
    return (np.allclose(hours.reshape(7, 24).sum(axis=1), days, atol=tol)
            and np.isclose(days.sum(), week, atol=tol))


def test_summing_matrix_shape_and_weights():
    assert S.shape == (176, 168)
    weights = structural_weights(S)
    assert list(weights[:168]) == [1] * 168
    assert list(weights[168:175]) == [24] * 7
    assert weights[175] == 168


@pytest.mark.parametrize("method", ALL_METHODS)
def test_output_is_coherent(method):
    # Random, deliberately incoherent "forecasts" on a realistic scale (kWh).
    y_hat = rng.uniform(50, 150, size=176)
    y_hat[168:175] *= 24   # daily values are roughly 24 hourly values
    y_hat[175] *= 168      # weekly value is roughly 168 hourly values
    assert not is_coherent(y_hat)
    assert is_coherent(method(y_hat, S))


@pytest.mark.parametrize("method", ALL_METHODS)
def test_works_on_many_vectors_at_once(method):
    # Shape (n, 176): each row must give the same result as reconciling it alone.
    many = rng.uniform(0, 100, size=(5, 176))
    together = method(many, S)
    one_by_one = np.vstack([method(row, S) for row in many])
    np.testing.assert_allclose(together, one_by_one, atol=1e-10)


def test_bottom_up_keeps_hourly_values():
    y_hat = rng.uniform(0, 100, size=176)
    np.testing.assert_allclose(reconcile_bu(y_hat, S)[:168], y_hat[:168], atol=1e-12)


@pytest.mark.parametrize("method", [reconcile_ols, reconcile_wls])
def test_coherent_input_is_unchanged(method):
    coherent = S @ rng.uniform(0, 100, size=168)  # built from hours, so coherent by construction
    np.testing.assert_allclose(method(coherent, S), coherent, atol=1e-8)


def test_hand_worked_toy_example():
    """
    Toy hierarchy: 2 days x 2 hours. All hourly and daily forecasts are 0, the weekly forecast is 7.

    S has rows h1,h2,h3,h4,d1,d2,week. By symmetry every hour gets the same value c.
    OLS:  S'S has row sums 3+2+1+1 = 7 and S'y = 7 for every hour, so 7c = 7 -> c = 1.
          Result: hours 1, days 2, week 4.
    WLS:  weights w = [1,1,1,1,2,2,4]. S'W^-1 S has row sums 1.75+0.75+0.25+0.25 = 3,
          S'W^-1 y = 7/4 for every hour, so 3c = 7/4 -> c = 7/12.
          Result: hours 7/12, days 7/6, week 7/3.
    BU:   hours stay 0, so everything is 0.
    """
    S_toy = build_summing_matrix(hours_per_day=2, days_per_week=2)
    y_hat = np.array([0, 0, 0, 0, 0, 0, 7.0])
    np.testing.assert_allclose(reconcile_ols(y_hat, S_toy), [1, 1, 1, 1, 2, 2, 4])
    c = 7 / 12
    np.testing.assert_allclose(reconcile_wls(y_hat, S_toy), [c, c, c, c, 2 * c, 2 * c, 4 * c])
    np.testing.assert_allclose(reconcile_bu(y_hat, S_toy), np.zeros(7))


def make_tiny_working_table(n_clients: int = 2, n_origins: int = 2) -> pd.DataFrame:
    """Build a working table with random base forecasts in the same format as forecast.py writes."""
    rows = []
    for client in [f"MT_{i:03d}" for i in range(n_clients)]:
        for origin in pd.date_range("2014-01-06", periods=n_origins, freq="W-MON"):
            for level, horizon, freq in [("hourly", 168, "h"), ("daily", 7, "D"), ("weekly", 1, "W-MON")]:
                for step in range(1, horizon + 1):
                    rows.append({
                        "client": client, "origin": origin, "level": level, "step": step,
                        "target_time": origin + (step - 1) * pd.tseries.frequencies.to_offset(freq),
                        "y_true": rng.uniform(0, 100), "method": "base", "y_hat": rng.uniform(0, 100),
                    })
    # Shuffle the rows so the test also checks that the function sorts correctly.
    return pd.DataFrame(rows).sample(frac=1, random_state=0)


def test_reconcile_working_table():
    table = make_tiny_working_table()
    extended = reconcile_working_table(table)
    # 4 methods (base + 3) x 2 clients x 2 origins x 176 numbers.
    assert len(extended) == 4 * 2 * 2 * 176
    assert extended["method"].value_counts().to_dict() == {"base": 704, "bu": 704, "ols": 704, "wls": 704}
    for (method, client, origin), group in extended.groupby(["method", "client", "origin"]):
        ordered = group.assign(rank=group["level"].map({"hourly": 0, "daily": 1, "weekly": 2}))
        y = ordered.sort_values(["rank", "step"])["y_hat"].to_numpy()
        assert is_coherent(y) == (method != "base")
    # Running it again must not duplicate the reconciled rows.
    assert len(reconcile_working_table(extended)) == len(extended)


def test_count_negative():
    table = pd.DataFrame({"method": ["base", "ols", "ols", "wls"], "y_hat": [1.0, -2.0, 3.0, -0.1]})
    assert count_negative(table).to_dict() == {"base": 0, "ols": 1, "wls": 1}
