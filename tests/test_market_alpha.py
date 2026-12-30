"""A "strategy" that is just the market must have (close to) zero alpha.

The strategy value dated at signal month t is the market return over the
*following* h months minus the risk-free return over the same months. It has
no skill by construction, so any factor-adjusted alpha is a method error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from src.analysis.calendar_time import (
    calendar_time_alpha,
    calendar_time_series,
    cohort_month_returns,
)
from src.analysis.double_sort import load_factors, regress_alpha

FACTOR_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
FRENCH_PRESENT = all(
    (config.RAW_DIR / "french" / f"{n}.parquet").exists() for n in ("ff5", "mom")
)
TOLERANCE_BPS = config.MIN_EFFECT_SIZE_BPS  # 50 bps a year


def _synthetic_factors(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2008-01-31", "2026-12-31", freq="M")
    fac = pd.DataFrame(
        rng.normal(0.0, 0.03, (len(idx), len(FACTOR_COLS))), idx, FACTOR_COLS
    )
    fac["Mkt-RF"] = rng.normal(0.008, 0.045, len(idx))
    fac["RF"] = 0.001
    return fac


def _future_market_excess(factors: pd.DataFrame, horizon: int) -> pd.Series:
    signal_months = pd.date_range("2010-01-31", "2023-12-31", freq="M")
    out = {}
    for t in signal_months:
        held = factors[factors.index > t].iloc[:horizon]
        market = (1 + held["Mkt-RF"] + held["RF"]).prod() - 1
        riskfree = (1 + held["RF"]).prod() - 1
        out[t] = market - riskfree
    return pd.Series(out)


def _check(factors: pd.DataFrame, horizon: int) -> None:
    strategy = _future_market_excess(factors, horizon)
    res = regress_alpha(strategy, factors, horizon_months=horizon)
    assert abs(res["alpha_bps"]) < TOLERANCE_BPS, (
        f"{horizon}m: the market itself gets alpha={res['alpha_bps']:.0f} bps/yr, "
        f"t={res['t_stat']:.2f}, R2={res['r2']:.3f}, "
        f"market beta={res['loadings']['Mkt-RF']:.2f}"
    )


@pytest.mark.parametrize("horizon", [3, 6, 12, 24])
def test_market_has_no_alpha_synthetic(horizon):
    _check(_synthetic_factors(), horizon)


@pytest.mark.skipif(not FRENCH_PRESENT, reason="French factor parquets not found")
@pytest.mark.parametrize("horizon", [3, 6, 12, 24])
def test_market_has_no_alpha_french(horizon):
    _check(load_factors(), horizon)


def _market_calendar_time(factors: pd.DataFrame, horizon: int) -> dict:
    """Same "strategy" run through the cohort machinery.

    One stock that returns the market and one that returns the risk-free rate,
    bought and sold short at every signal date.
    """
    returns = pd.DataFrame(
        {"MKT": factors["Mkt-RF"] + factors["RF"], "CASH": factors["RF"]}
    )
    dates = pd.date_range("2010-01-31", "2023-12-31", freq="M")[2::3]
    legs = [(d, ["MKT"], ["CASH"]) for d in dates]
    series = calendar_time_series(cohort_month_returns(legs, returns, horizon))
    return calendar_time_alpha(series, factors)


@pytest.mark.parametrize("horizon", [3, 6, 12, 24])
def test_market_has_no_alpha_calendar_time_synthetic(horizon):
    res = _market_calendar_time(_synthetic_factors(), horizon)
    assert abs(res["alpha_bps"]) < TOLERANCE_BPS
    assert res["loadings"]["Mkt-RF"] == pytest.approx(1.0)


@pytest.mark.skipif(not FRENCH_PRESENT, reason="French factor parquets not found")
@pytest.mark.parametrize("horizon", [3, 6, 12, 24])
def test_market_has_no_alpha_calendar_time_french(horizon):
    res = _market_calendar_time(load_factors(), horizon)
    assert abs(res["alpha_bps"]) < TOLERANCE_BPS


def test_cohort_is_held_from_the_month_after_the_signal():
    months = pd.date_range("2020-01-31", periods=6, freq="M")
    returns = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}, index=months)
    held = cohort_month_returns([(pd.Timestamp("2020-01-13"), ["A"], [])], returns, 3)
    assert list(held["month"]) == list(months[1:4])
    assert list(held["ret"]) == pytest.approx([0.2, 0.3, 0.4])
