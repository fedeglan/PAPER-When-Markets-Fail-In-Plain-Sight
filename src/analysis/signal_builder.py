"""Signal construction for the consensus-upside × QIO panel.

This module builds the firm-relative analyst-consensus upside signal
that drives the paper. The pipeline (in `notebooks/01_signal_construction.py`)
is:

    raw price-target panel
        --> apply_quality_filters (drop NaN/extreme/penny stocks)
        --> filter to point-in-time S&P 500 members
        --> compute_relative_upside (expanding percentile rank by ticker)

The resulting `upside_pct` column is the firm-relative percentile rank
of the current quarter's `upside_raw = pt_mean / price_close - 1`
against the firm's own prior history. A rank near 1.0 means analysts
are unusually optimistic relative to that firm's history; a rank near
0.0 means unusually pessimistic.

All filters and the minimum-history threshold are configured via
``config.py`` (`MAX_UPSIDE_RAW`, `MIN_PRICE_CLOSE`, `MIN_HISTORY_QUARTERS`).

Public API
----------
- :func:`apply_quality_filters`
- :func:`compute_relative_upside`
- :func:`load_sp500_history`
- :func:`is_sp500_member_vec`
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import config


def apply_quality_filters(pt: pd.DataFrame) -> pd.DataFrame:
    """Drop low-coverage, extreme, and penny-stock observations.

    Applies four filters jointly:

    * ``pt_std`` is not NaN  (coverage: at least one analyst)
    * ``upside_raw`` is not NaN  (coverage)
    * ``|upside_raw| < config.MAX_UPSIDE_RAW``  (drop ±200%+ outliers)
    * ``price_close > config.MIN_PRICE_CLOSE``  (penny-stock exclusion)

    Parameters
    ----------
    pt : pd.DataFrame
        Long-format price-target panel. Required columns:
        ``pt_std``, ``upside_raw``, ``price_close``.

    Returns
    -------
    pd.DataFrame
        Filtered copy of ``pt`` with row order preserved.
    """
    mask = (
        pt["pt_std"].notna()
        & pt["upside_raw"].notna()
        & (pt["upside_raw"].abs() < config.MAX_UPSIDE_RAW)
        & (pt["price_close"] > config.MIN_PRICE_CLOSE)
    )
    return pt.loc[mask].copy()


def _expanding_pct_rank(x: pd.Series) -> pd.Series:
    """Expanding (point-in-time) percentile rank of ``x`` against its own history.

    Internal helper for :func:`compute_relative_upside`. For each
    position ``i``, computes the fraction of the prior history
    (inclusive of position ``i``) at-or-below ``x[i]``. Positions with
    fewer than ``config.MIN_HISTORY_QUARTERS`` non-NaN observations of
    history are returned as NaN.
    """
    out = pd.Series(index=x.index, dtype=float)
    vals = x.to_numpy()
    n = len(vals)
    for i in range(n):
        if i < config.MIN_HISTORY_QUARTERS - 1:
            out.iloc[i] = np.nan
            continue
        hist = vals[: i + 1]
        hist = hist[~pd.isna(hist)]
        cur = vals[i]
        if pd.isna(cur) or len(hist) < config.MIN_HISTORY_QUARTERS:
            out.iloc[i] = np.nan
        else:
            out.iloc[i] = float((hist <= cur).mean())
    return out


def compute_relative_upside(panel: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time expanding percentile rank of ``upside_raw`` within each ticker.

    For each ticker-quarter, ``upside_pct`` is the fraction of the
    ticker's prior history (inclusive) whose ``upside_raw`` is at or
    below the current value. A minimum history of
    ``config.MIN_HISTORY_QUARTERS`` quarters is required; earlier rows
    are NaN. The transform is point-in-time: position ``i`` only sees
    history up to and including ``i``.

    Parameters
    ----------
    panel : pd.DataFrame
        Long-format panel. Required columns: ``ticker``, ``date``,
        ``upside_raw``.

    Returns
    -------
    pd.DataFrame
        Copy of ``panel`` sorted by (ticker, date) with a new column
        ``upside_pct`` ∈ [0, 1] (or NaN for under-history rows).
    """
    panel = panel.sort_values(["ticker", "date"]).copy()
    panel["upside_pct"] = (
        panel.groupby("ticker")["upside_raw"].transform(_expanding_pct_rank)
    )
    return panel


def load_sp500_history(path: str | Path | None = None) -> pd.DataFrame:
    """Load the S&P 500 daily-snapshot constituent history.

    Reads the comma-separated-tickers CSV produced by
    ``src.data.sp500_universe.SP500Universe.download()`` and converts
    each row's ticker list into a ``frozenset`` for O(1) membership
    lookup.

    Parameters
    ----------
    path : str or Path, optional
        Path to ``sp500_history.csv``. Defaults to
        ``config.RAW_DIR / "sp500_constituents" / "sp500_history.csv"``.

    Returns
    -------
    pd.DataFrame
        DataFrame sorted by ``date`` with columns ``date``, ``tickers``
        (the original comma-separated string), and ``member_set``
        (a ``frozenset`` of tickers as of that date).
    """
    path = path or (config.RAW_DIR / "sp500_constituents" / "sp500_history.csv")
    sp = pd.read_csv(path)
    sp["date"] = pd.to_datetime(sp["date"])
    sp = sp.sort_values("date").reset_index(drop=True)
    sp["member_set"] = sp["tickers"].apply(
        lambda s: frozenset(t.strip() for t in s.split(","))
    )
    return sp


def is_sp500_member_vec(
    tickers: Iterable[str],
    dates: Iterable,
    sp500_df: pd.DataFrame,
) -> list[bool]:
    """Vectorized point-in-time S&P 500 membership lookup.

    For each ``(ticker, date)`` pair, returns ``True`` iff ``ticker``
    was in the most recent S&P 500 snapshot on or before ``date``.
    Uses ``np.searchsorted`` for O(log n) per-row lookup against the
    snapshot index.

    Parameters
    ----------
    tickers : iterable of str
        Trading tickers (one per row).
    dates : iterable of datetime-like
        Signal dates (one per row, same length as ``tickers``).
    sp500_df : pd.DataFrame
        Output of :func:`load_sp500_history`. Must have columns
        ``date`` (sorted ascending) and ``member_set`` (frozenset).

    Returns
    -------
    list[bool]
        One Boolean per input row. ``False`` for dates earlier than the
        first snapshot in ``sp500_df``.
    """
    idx = sp500_df["date"].to_numpy()
    members = sp500_df["member_set"].to_numpy()
    out = []
    dates_arr = pd.to_datetime(dates).to_numpy()
    for t, d in zip(tickers, dates_arr):
        pos = idx.searchsorted(d, side="right") - 1
        out.append(False if pos < 0 else (t in members[pos]))
    return out
