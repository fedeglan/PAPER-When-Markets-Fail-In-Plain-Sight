"""Double-sort portfolio construction and factor-alpha regressions.

The identification unit is a *signal date* (quarter-end). For each
signal date we sort firms into ``n_upside`` quintiles on
``upside_pct`` and ``n_qio`` terciles on ``qio``, then compute the
equal-weighted forward return in each cell. The long–short spread
used in the paper is the (Q5, HIGH-QIO) − (Q5, LOW-QIO) cell return
per signal date.

Factor adjustment must use factor returns from the months in which the
position is held, never from the signal month. The paper's main
estimator is calendar-time portfolios
(:mod:`src.analysis.calendar_time`). :func:`regress_alpha` is the
control: it regresses the cumulative spread on the FF5 + Momentum
factors compounded over the same holding window.

Public API
----------
- :func:`double_sort`
- :func:`load_factors`
- :func:`regress_alpha`
- :func:`cumulative_factors`
- :func:`hac_alpha`
- :func:`long_short_spread`
- :data:`HORIZON_MONTHS`
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config

FACTOR_COLS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM")


def double_sort(
    panel: pd.DataFrame,
    upside_col: str = "upside_pct",
    qio_col: str = "qio",
    return_col: str = "fwd_return_12m",
    n_upside: int = 5,
    n_qio: int = 3,
    min_obs: int = 30,
) -> pd.DataFrame:
    """Sort firms into upside × QIO cells and aggregate forward returns.

    For each unique signal date in ``panel``, partitions the cross-section
    into ``n_upside`` quantiles on ``upside_col`` and ``n_qio`` quantiles
    on ``qio_col``, then computes the equal-weighted mean of
    ``return_col`` within each ``(upside_q, qio_q)`` cell.

    Dates with fewer than ``min_obs`` non-NaN observations on the three
    required columns are skipped silently. Date-cells where ``pd.qcut``
    fails (e.g. constant column, too few unique values) are also skipped.

    Parameters
    ----------
    panel : pd.DataFrame
        Long panel containing at least ``date``, ``upside_col``,
        ``qio_col``, and ``return_col``.
    upside_col : str, default ``"upside_pct"``
        Column to quantile-sort on the upside dimension.
    qio_col : str, default ``"qio"``
        Column to quantile-sort on the ownership dimension.
    return_col : str, default ``"fwd_return_12m"``
        Forward-return column to aggregate within each cell.
    n_upside : int, default 5
        Number of upside quantiles. Quantile labels are ``1..n_upside``
        (low to high).
    n_qio : int, default 3
        Number of QIO quantiles. If ``n_qio == 3`` the labels are
        ``["LOW", "MED", "HIGH"]``; otherwise integer labels ``1..n_qio``.
    min_obs : int, default 30
        Minimum non-NaN cross-section size per date.

    Returns
    -------
    pd.DataFrame
        Long DataFrame with one row per ``(date, upside_quintile,
        qio_tercile)`` cell. Columns: ``date``, ``upside_quintile``,
        ``qio_tercile``, ``n`` (cell size), ``ret`` (mean return).
    """
    results = []
    qio_labels = ["LOW", "MED", "HIGH"] if n_qio == 3 else list(range(1, n_qio + 1))

    for date, q in panel.groupby("date", sort=True):
        q = q.dropna(subset=[upside_col, qio_col, return_col])
        if len(q) < min_obs:
            continue
        try:
            q = q.copy()
            q["upside_q"] = pd.qcut(
                q[upside_col], n_upside, labels=list(range(1, n_upside + 1))
            )
            q["qio_t"] = pd.qcut(q[qio_col], n_qio, labels=qio_labels)
        except ValueError:
            continue
        for uq in range(1, n_upside + 1):
            for qt in qio_labels:
                cell = q[(q["upside_q"] == uq) & (q["qio_t"] == qt)]
                if len(cell) == 0:
                    continue
                results.append(
                    {
                        "date": date,
                        "upside_quintile": uq,
                        "qio_tercile": qt,
                        "n": int(len(cell)),
                        "ret": float(cell[return_col].mean()),
                    }
                )
    return pd.DataFrame(results)


def load_factors() -> pd.DataFrame:
    """Load FF5 + MOM factors as a single monthly DataFrame.

    Reads parquet files from ``config.RAW_DIR / "french" /``. The
    momentum column is renamed from ``Mom`` to ``MOM`` to match the
    convention used in :func:`regress_alpha`. Both indices are
    coerced to month-end timestamps before joining.

    Returns
    -------
    pd.DataFrame
        Monthly factor DataFrame with month-end ``DatetimeIndex`` and
        columns ``Mkt-RF``, ``SMB``, ``HML``, ``RMW``, ``CMA``, ``RF``,
        ``MOM`` (the inner-join across FF5 and momentum).
    """
    ff5 = pd.read_parquet(config.RAW_DIR / "french" / "ff5.parquet")
    mom = pd.read_parquet(config.RAW_DIR / "french" / "mom.parquet")
    ff5.index = pd.to_datetime(ff5.index).to_period("M").to_timestamp("M")
    mom.index = pd.to_datetime(mom.index).to_period("M").to_timestamp("M")
    fac = ff5.join(mom, how="inner").rename(columns={"Mom": "MOM"})
    return fac


HORIZON_MONTHS: dict[str, int] = {"3m": 3, "6m": 6, "12m": 12, "24m": 24}
"""Lookup from horizon label to number of months. Used to annualize
the regression intercept consistently across horizons."""


def cumulative_factors(factors: pd.DataFrame, horizon_months: int) -> pd.DataFrame:
    """Compound each factor over months ``t+1 .. t+horizon``, indexed by ``t``.

    ``Mkt-RF`` is the compounded market return minus the compounded
    risk-free rate; the other factors are long-short returns and are
    compounded directly. Months without a full forward window are NaN.
    """

    def compound(x: pd.DataFrame | pd.Series):
        trailing = (1.0 + x).rolling(horizon_months).apply(np.prod, raw=True) - 1.0
        return trailing.shift(-horizon_months)

    others = [c for c in factors.columns if c not in ("Mkt-RF", "RF")]
    out = compound(factors[others])
    out["Mkt-RF"] = compound(factors["Mkt-RF"] + factors["RF"]) - compound(
        factors["RF"]
    )
    return out


def hac_alpha(
    y: pd.Series,
    factors: pd.DataFrame,
    factor_cols: Iterable[str] = FACTOR_COLS,
    nw_lags: int = 6,
    annualization: float = 12.0,
) -> dict:
    """OLS of ``y`` on ``factors`` (same index) with Newey–West errors.

    Returns ``alpha_bps`` (intercept × ``annualization`` × 10,000),
    ``t_stat``, ``n``, ``loadings`` and ``r2``. With fewer than 10
    overlapping observations, ``alpha_bps`` and ``t_stat`` are NaN.
    """
    cols = list(factor_cols)
    df = y.rename("y").to_frame().join(factors[cols], how="inner").dropna()
    if len(df) < 10:
        return {
            "alpha_bps": float("nan"),
            "t_stat": float("nan"),
            "n": int(len(df)),
            "loadings": {},
        }
    X = sm.add_constant(df[cols])
    model = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    return {
        "alpha_bps": float(model.params["const"] * annualization * 10000),
        "t_stat": float(model.tvalues["const"]),
        "n": int(len(df)),
        "loadings": {c: float(model.params[c]) for c in cols},
        "r2": float(model.rsquared),
    }


def regress_alpha(
    spread: pd.Series,
    factors: pd.DataFrame,
    factor_cols: Iterable[str] = FACTOR_COLS,
    nw_lags: int = 6,
    horizon_months: int = 12,
) -> dict:
    """Alpha of a cumulative forward spread against same-window factors.

    Parameters
    ----------
    spread : pd.Series
        Long–short spread indexed by *signal* date. Each value is the
        return over the ``horizon_months`` months after the signal
        month. Dates within a month are averaged.
    factors : pd.DataFrame
        Monthly factors as returned by :func:`load_factors`. They are
        compounded over months ``t+1 .. t+horizon_months``.
    factor_cols, nw_lags
        Passed to :func:`hac_alpha`.
    horizon_months : int, default 12
        Holding period. Drives both the factor window and the
        annualization (``12 / horizon_months``).

    Returns
    -------
    dict
        See :func:`hac_alpha`.
    """
    s = spread.copy()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp("M")
    s = s.groupby(level=0).mean()
    return hac_alpha(
        s,
        cumulative_factors(factors, horizon_months),
        factor_cols,
        nw_lags,
        annualization=12.0 / horizon_months,
    )


def long_short_spread(
    ds: pd.DataFrame,
    long_q: int = 5,
    short_q: int = 5,
) -> pd.Series:
    """Construct the (top-upside, HIGH-QIO) − (top-upside, LOW-QIO) spread.

    Selects the (``upside_quintile == long_q``, ``qio_tercile ==
    "HIGH"``) cell as the long leg and the (``upside_quintile ==
    short_q``, ``qio_tercile == "LOW"``) cell as the short leg, then
    returns their difference indexed by signal date. NaN rows
    (missing either leg on a given date) are dropped.

    Parameters
    ----------
    ds : pd.DataFrame
        Output of :func:`double_sort`. Must have columns
        ``date``, ``upside_quintile``, ``qio_tercile``, ``ret``.
    long_q : int, default 5
        Upside quintile to use for the long leg.
    short_q : int, default 5
        Upside quintile to use for the short leg.

    Returns
    -------
    pd.Series
        Per-date long–short spread, ``date``-indexed.
    """
    long_s = ds[
        (ds["upside_quintile"] == long_q) & (ds["qio_tercile"] == "HIGH")
    ].set_index("date")["ret"]
    short_s = ds[
        (ds["upside_quintile"] == short_q) & (ds["qio_tercile"] == "LOW")
    ].set_index("date")["ret"]
    return (long_s - short_s).dropna()
