"""Synthetic-data tests for src.analysis.double_sort.

Each test uses small hand-crafted inputs so expected outputs can be
computed by inspection or reduced to a known regression problem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.double_sort import (
    HORIZON_MONTHS,
    double_sort,
    hac_alpha,
    long_short_spread,
    regress_alpha,
)


# ── double_sort ────────────────────────────────────────────────────────────


def _make_synthetic_panel(n_dates: int = 4, n_per_date: int = 90, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="QE")
    rows = []
    for d in dates:
        rows.append(
            pd.DataFrame(
                {
                    "date": [d] * n_per_date,
                    "upside_pct": rng.uniform(0, 1, n_per_date),
                    "qio": rng.uniform(0, 1, n_per_date),
                    "fwd_return_12m": rng.normal(0, 0.1, n_per_date),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_double_sort_returns_one_row_per_cell():
    panel = _make_synthetic_panel(n_dates=4, n_per_date=90)
    ds = double_sort(panel)
    assert set(ds["upside_quintile"].unique()) == {1, 2, 3, 4, 5}
    assert set(ds["qio_tercile"].unique()) == {"LOW", "MED", "HIGH"}
    # 4 dates × 5 quintiles × 3 terciles = 60 max
    assert len(ds) <= 4 * 5 * 3
    # Each cell must have at least one observation
    assert (ds["n"] > 0).all()


def test_double_sort_skips_dates_below_min_obs():
    panel = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-01")] * 20,
            "upside_pct": np.linspace(0, 1, 20),
            "qio": np.linspace(0, 1, 20),
            "fwd_return_12m": np.linspace(-0.1, 0.1, 20),
        }
    )
    ds = double_sort(panel, min_obs=30)
    assert ds.empty


def test_double_sort_drops_rows_with_nan_in_required_cols():
    panel = _make_synthetic_panel(n_dates=4, n_per_date=90)
    # Inject NaNs in qio for one date — that date should still produce
    # cells from the remaining non-NaN rows.
    mask = panel["date"] == panel["date"].iloc[0]
    panel.loc[mask & (panel.index < 5), "qio"] = np.nan
    ds = double_sort(panel)
    # Should not crash; should still have 4 dates' worth of cells
    assert ds["date"].nunique() == 4


# ── long_short_spread ──────────────────────────────────────────────────────


def test_long_short_spread_difference():
    ds = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"] * 4 + ["2020-04-01"] * 4),
            "upside_quintile": [5, 5, 1, 1, 5, 5, 1, 1],
            "qio_tercile": ["HIGH", "LOW", "HIGH", "LOW", "HIGH", "LOW", "HIGH", "LOW"],
            "ret": [0.10, 0.04, 0.05, 0.03, 0.12, 0.05, 0.06, 0.04],
        }
    )
    spread = long_short_spread(ds)
    assert len(spread) == 2
    assert spread.loc[pd.Timestamp("2020-01-01")] == pytest.approx(0.06)
    assert spread.loc[pd.Timestamp("2020-04-01")] == pytest.approx(0.07)


def test_long_short_spread_drops_dates_missing_a_leg():
    ds = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"] * 2 + ["2020-04-01"]),
            "upside_quintile": [5, 5, 5],
            "qio_tercile": ["HIGH", "LOW", "HIGH"],  # 2020-04-01 missing LOW
            "ret": [0.10, 0.04, 0.12],
        }
    )
    spread = long_short_spread(ds)
    # Only the first date has both legs
    assert len(spread) == 1
    assert spread.loc[pd.Timestamp("2020-01-01")] == pytest.approx(0.06)


# ── regress_alpha ──────────────────────────────────────────────────────────


def test_regress_alpha_recovers_known_intercept():
    """With orthogonal noise factors and a synthetic spread = c + ε, the
    OLS intercept should recover c. With horizon_months=12 the
    annualization multiplier is 1, so alpha_bps = c * 10000.
    """
    rng = np.random.default_rng(123)
    n = 60
    dates = pd.date_range("2015-01-31", periods=n, freq="ME")

    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0, 0.04, n),
            "SMB": rng.normal(0, 0.02, n),
            "HML": rng.normal(0, 0.02, n),
            "RMW": rng.normal(0, 0.02, n),
            "CMA": rng.normal(0, 0.02, n),
            "MOM": rng.normal(0, 0.03, n),
        },
        index=dates,
    )
    c = 0.005  # 50 bps/month if horizon=12
    spread = pd.Series(c + rng.normal(0, 0.001, n), index=dates)

    result = hac_alpha(spread, factors)
    result["alpha_bps"] /= 12  # per month
    expected_bps = c * 10000  # 50
    # Tolerance ±20 bps for the small noise (σ=10 bps/mo, n=60 → SE≈1.3)
    assert result["alpha_bps"] == pytest.approx(expected_bps, abs=20)
    assert result["t_stat"] > 5  # very significant
    assert result["n"] == n
    assert "Mkt-RF" in result["loadings"]
    assert 0 <= result["r2"] <= 1


def test_regress_alpha_horizon_annualization():
    """Halving the horizon should double the annualized alpha.

    With horizon_months=6, annualization = 12/6 = 2, so the same
    monthly intercept should produce twice the alpha_bps.
    """
    rng = np.random.default_rng(456)
    n = 60
    dates = pd.date_range("2015-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(
        {c: rng.normal(0, 0.02, n) for c in
         ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]},
        index=dates,
    )
    spread = pd.Series(0.005 + rng.normal(0, 0.001, n), index=dates)

    r12 = hac_alpha(spread, factors, annualization=1.0)
    r6 = hac_alpha(spread, factors, annualization=2.0)
    # The intercept estimate is identical; annualization doubles
    assert r6["alpha_bps"] == pytest.approx(r12["alpha_bps"] * 2, rel=1e-9)


def test_regress_alpha_too_few_obs_returns_nan():
    factors = pd.DataFrame(
        {c: [0.0] * 5 for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]},
        index=pd.date_range("2020-01-31", periods=5, freq="ME"),
    )
    spread = pd.Series([0.01] * 5, index=factors.index)
    result = hac_alpha(spread, factors)
    assert np.isnan(result["alpha_bps"])
    assert np.isnan(result["t_stat"])
    assert result["n"] == 5
    assert result["loadings"] == {}


def test_horizon_months_constants():
    assert HORIZON_MONTHS == {"3m": 3, "6m": 6, "12m": 12, "24m": 24}
