"""Calendar-time long-short portfolios with overlapping cohorts.

A cohort is the set of stocks selected in signal month ``m``. It is held in
months ``m+1 .. m+h``. The portfolio return in month ``t`` is the simple
average over the cohorts active in ``t``, so it can be regressed on the factor
returns of that same month.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.analysis.double_sort import FACTOR_COLS, hac_alpha


def month_end_index(index: pd.Index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(index)).to_period("M").to_timestamp("M")


def monthly_returns(daily_prices: pd.DataFrame) -> pd.DataFrame:
    """Month-end to month-end returns from daily adjusted closes (no filling)."""
    last = daily_prices.groupby(month_end_index(daily_prices.index)).last()
    last = last.reindex(pd.date_range(last.index[0], last.index[-1], freq="M"))
    return last / last.shift(1) - 1.0


def cohort_month_returns(
    legs: list[tuple[pd.Timestamp, list[str], list[str]]],
    returns: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Return of every (cohort, held month).

    ``legs`` holds one ``(signal_date, long_tickers, short_tickers)`` per signal
    date; an empty short list means a long-only portfolio. Dates that fall in
    the same month form one cohort and are weighted equally; a date counts in a
    month only if every requested leg has a return.
    """
    values = returns.to_numpy(dtype=float)
    column = {t: i for i, t in enumerate(returns.columns)}
    by_month: dict[pd.Timestamp, list] = {}
    for date, long, short in legs:
        month = pd.Timestamp(date).to_period("M").to_timestamp("M")
        by_month.setdefault(month, []).append((long, short))

    rows = []
    for month, dates in by_month.items():
        start = returns.index.searchsorted(month, side="right")
        block = values[start : start + horizon]
        if not len(block):
            continue
        per_date = []
        for long, short in dates:
            leg = _row_mean(block[:, [column[t] for t in long]])
            if short:
                leg = leg - _row_mean(block[:, [column[t] for t in short]])
            per_date.append(leg)
        cohort = _row_mean(np.column_stack(per_date))
        for t, r in zip(returns.index[start : start + horizon], cohort):
            rows.append((month, t, r))
    return pd.DataFrame(rows, columns=["cohort", "month", "ret"]).dropna()


def _row_mean(a: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(a)
    n = ok.sum(axis=1)
    total = np.where(ok, a, 0.0).sum(axis=1)
    return np.divide(total, n, out=np.full(len(a), np.nan), where=n > 0)


def calendar_time_series(cohorts: pd.DataFrame) -> pd.Series:
    """Average the active cohorts month by month."""
    return cohorts.groupby("month")["ret"].mean()


def calendar_time_alpha(
    series: pd.Series,
    factors: pd.DataFrame,
    factor_cols: Iterable[str] = FACTOR_COLS,
    nw_lags: int = 6,
) -> dict:
    """Monthly alpha, annualized, against the factors of the same month."""
    s = series.copy()
    s.index = month_end_index(s.index)
    return hac_alpha(s, factors, factor_cols, nw_lags, annualization=12.0)
