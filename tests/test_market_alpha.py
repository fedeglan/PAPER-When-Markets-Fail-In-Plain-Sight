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
