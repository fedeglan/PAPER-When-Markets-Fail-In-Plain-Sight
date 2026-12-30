"""Portfolio definitions and estimators for the revision."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.analysis.calendar_time import (
    calendar_time_alpha,
    calendar_time_series,
    cohort_month_returns,
    month_end_index,
    monthly_returns,
)
from src.analysis.double_sort import cumulative_factors, hac_alpha, load_factors

LAGS = {"15aug": "08-15", "30jun": "06-30"}
OUT = config.OUTPUT_DIR / "revision"


def load_prices() -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED / "price_history.parquet").sort_index()


def merge_qio(signal: pd.DataFrame, available: str) -> pd.DataFrame:
    """Point-in-time merge of ownership usable from ``<year>-<available>``."""
    q = pd.read_parquet(config.PROCESSED / "ownership_panel_lseg_final.parquet")
    q = q.rename(
        columns={"quasi_indexer_ownership": "qio", "n_filers": "n_qix_holders"}
    )
    q["qio_date"] = pd.to_datetime(
        q["formation_year"].astype(str) + "-" + available
    ).astype("datetime64[ns]")
    q["ticker"] = q["ticker"].astype(str)
    left = signal.copy()
    left["date"] = left["date"].astype("datetime64[ns]")
    left["ticker"] = left["ticker"].astype(str)
    out = pd.merge_asof(
        left.sort_values("date"),
        q[["ticker", "qio_date", "qio", "n_qix_holders"]].sort_values("qio_date"),
        left_on="date",
        right_on="qio_date",
        by="ticker",
        direction="backward",
    )
    out["qio"] = out["qio"].astype(float)
    out["n_qix_holders"] = out["n_qix_holders"].astype(float)
    return out.reset_index(drop=True)


def has_entry_price(panel: pd.DataFrame, prices: pd.DataFrame) -> np.ndarray:
    """True if the stock has a price on the first trading day after the signal."""
    pos = prices.index.searchsorted(panel["date"], side="right")
    values = prices.to_numpy()
    col = {t: i for i, t in enumerate(prices.columns)}
    return np.array(
        [
            t in col and p < len(values) and not np.isnan(values[p, col[t]])
            for t, p in zip(panel["ticker"], pos)
        ]
    )


class Data:
    """Panels for both ownership lags, monthly returns and factors."""

    def __init__(self) -> None:
        signal = pd.read_parquet(config.PROCESSED / "signal_panel.parquet")
        self.prices = load_prices()
        self.returns = monthly_returns(self.prices)
        self.factors = load_factors()
        self.panels = {k: merge_qio(signal, v) for k, v in LAGS.items()}
        for p in self.panels.values():
            p["has_price"] = has_entry_price(p, self.prices)
        self._cum = {}

    def cumulative(self, horizon: int):
        """Compounded stock returns and factors over months t+1..t+h."""
        if horizon not in self._cum:
            growth = 1.0 + self.returns
            stock = growth.rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1
            fac = cumulative_factors(self.factors, horizon)
            rf = self.factors["RF"]
            fac["RF"] = (1 + rf).rolling(horizon).apply(np.prod, raw=True).shift(
                -horizon
            ) - 1
            self._cum[horizon] = (stock, fac)
        return self._cum[horizon]


def legs(
    panel: pd.DataFrame,
    upside_col: str = "upside_pct",
    qio_col: str = "qio",
    n_up: int = 5,
    n_q: int = 3,
    long=(5, 3),
    short=(5, 1),
    min_obs: int = 30,
    by: str = "date",
):
    """``(date, long_tickers, short_tickers)`` per signal date.

    ``long``/``short`` are ``(upside bucket, ownership bucket)``; ``None`` in a
    position means "all buckets". ``short=None`` gives a long-only portfolio.
    ``by="quarter"`` pools each calendar quarter (last signal per ticker) and
    dates the cohort at the quarter end.
    """
    p = panel[panel["has_price"]].dropna(subset=[upside_col, qio_col])
    if by == "quarter":
        p = p.assign(key=p["date"].dt.to_period("Q").dt.to_timestamp("Q"))
        p = p.sort_values("date").drop_duplicates(["key", "ticker"], keep="last")
    else:
        p = p.assign(key=p["date"])
    out = []
    for key, q in p.groupby("key", sort=True):
        if len(q) < min_obs:
            continue
        try:
            u = pd.qcut(q[upside_col], n_up, labels=False) + 1
            o = pd.qcut(q[qio_col], n_q, labels=False) + 1
        except ValueError:
            continue
        tickers = q["ticker"].to_numpy()

        def pick(cell):
            mask = np.ones(len(q), bool)
            if cell[0] is not None:
                mask &= u.to_numpy() == cell[0]
            if cell[1] is not None:
                mask &= o.to_numpy() == cell[1]
            return list(tickers[mask])

        a = pick(long)
        b = pick(short) if short else []
        if a and (b or not short):
            out.append((key, a, b))
    return out


def alpha_calendar(data: Data, ll, horizon: int, long_only=False, nw_lags=6, excl=None):
    """Calendar-time alpha. Long-only portfolios are taken in excess of RF."""
    cohorts = cohort_month_returns(ll, data.returns, horizon)
    series = calendar_time_series(cohorts)
    if long_only:
        series = (series - data.factors["RF"].reindex(series.index)).dropna()
    res = calendar_time_alpha(series, data.factors, nw_lags=nw_lags)
    res["raw_bps"] = float(series[series.index <= data.factors.index[-1]].mean() * 12e4)
    return res


def cumulative_spread(data: Data, ll, horizon: int, long_only=False) -> pd.Series:
    stock, fac = data.cumulative(horizon)
    values = stock.to_numpy()
    col = {t: i for i, t in enumerate(stock.columns)}
    rows = {}
    dates = month_end_index([d for d, _, _ in ll])
    for (_, long, short), month in zip(ll, dates):
        row = stock.index.get_loc(month)
        leg = values[row, [col[t] for t in long]]
        v = np.nanmean(leg) if np.isfinite(leg).any() else np.nan
        if short:
            other = values[row, [col[t] for t in short]]
            v -= np.nanmean(other) if np.isfinite(other).any() else np.nan
        if long_only:
            v -= fac["RF"].get(month, np.nan)
        rows.setdefault(month, []).append(v)
    return pd.Series({m: np.nanmean(v) for m, v in rows.items() if np.isfinite(v).any()})


def alpha_cumulative(data: Data, ll, horizon: int, long_only=False, nw_lags=6):
    s = cumulative_spread(data, ll, horizon, long_only)
    _, fac = data.cumulative(horizon)
    res = hac_alpha(s, fac, nw_lags=nw_lags, annualization=12.0 / horizon)
    used = s.reindex(fac.dropna().index).dropna()
    res["raw_bps"] = float(used.mean() * 1e4 * 12 / horizon)
    return res


def both(data: Data, ll, horizon: int, long_only=False, nw_lags=6):
    """Rows for the two estimators."""
    for method, fn in (("calendar", alpha_calendar), ("cumulative", alpha_cumulative)):
        r = fn(data, ll, horizon, long_only=long_only, nw_lags=nw_lags)
        yield {
            "method": method,
            "horizon": horizon,
            "alpha_bps": round(r["alpha_bps"], 4),
            "t_stat": round(r["t_stat"], 4),
            "raw_bps": round(r.get("raw_bps", np.nan), 4),
            "r2": round(r.get("r2", np.nan), 5),
            "n": r["n"],
        }
