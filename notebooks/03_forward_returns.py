"""Step 3: Download adjusted daily prices, compute forward returns at 3/6/12/24m.

Caches raw daily prices to `data/processed/price_history.parquet` and the S&P
benchmark to `data/processed/sp500_prices.parquet`. Re-running this script is
free once the caches exist.

Inputs : data/processed/signal_qio_panel.parquet
Outputs: data/processed/price_history.parquet
         data/processed/sp500_prices.parquet
         data/processed/analysis_panel.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

import config


PRICE_CACHE = config.PROCESSED / "price_history.parquet"
SP_CACHE = config.PROCESSED / "sp500_prices.parquet"


def download_prices(tickers: list[str]) -> pd.DataFrame:
    if PRICE_CACHE.exists():
        print(f"Using cached price history at {PRICE_CACHE}")
        return pd.read_parquet(PRICE_CACHE)

    print(f"Downloading daily prices for {len(tickers)} tickers...")
    data = yf.download(
        tickers,
        start=config.SAMPLE_START,
        end="2026-12-31",
        progress=True,
        auto_adjust=True,
        group_by="column",
        threads=True,
    )
    # yfinance returns a MultiIndex when multiple tickers; pick Close
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"].copy()
    else:
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices.to_parquet(PRICE_CACHE)
    return prices


def download_benchmark() -> pd.Series:
    if SP_CACHE.exists():
        return pd.read_parquet(SP_CACHE).iloc[:, 0]
    sp = yf.download(
        "^GSPC",
        start=config.SAMPLE_START,
        end="2026-12-31",
        auto_adjust=True,
        progress=False,
    )["Close"]
    # yfinance may return a DataFrame with ticker-level columns
    if isinstance(sp, pd.DataFrame):
        sp = sp.iloc[:, 0]
    sp.to_frame("sp500").to_parquet(SP_CACHE)
    return sp


def fwd_return(px: pd.Series, signal_date: pd.Timestamp, horizon: int) -> float:
    """Return from the first trading day strictly AFTER signal_date to
    signal_date + horizon trading days."""
    if px is None or len(px) == 0:
        return float("nan")
    future = px[px.index > signal_date]
    if len(future) == 0:
        return float("nan")
    if len(future) < horizon:
        return float("nan")
    start = future.iloc[0]
    end = future.iloc[horizon - 1]
    if pd.isna(start) or pd.isna(end) or start <= 0:
        return float("nan")
    return float(end / start - 1.0)


def compute_horizon_returns(
    panel: pd.DataFrame, prices: pd.DataFrame, sp: pd.Series
) -> pd.DataFrame:
    tickers = panel["ticker"].to_numpy()
    dates = pd.to_datetime(panel["date"]).to_numpy()

    for label, h in config.HORIZONS.items():
        fwd = np.full(len(panel), np.nan)
        bm = np.full(len(panel), np.nan)
        for i, (t, d) in enumerate(zip(tickers, dates)):
            d_ts = pd.Timestamp(d)
            s = prices[t] if t in prices.columns else None
            fwd[i] = fwd_return(s, d_ts, h)
            bm[i] = fwd_return(sp, d_ts, h)
        panel[f"fwd_return_{label}"] = fwd
        panel[f"bm_return_{label}"] = bm
        panel[f"excess_return_{label}"] = fwd - bm
        cov = np.mean(~np.isnan(fwd))
        m = np.nanmean(fwd) if np.any(~np.isnan(fwd)) else float("nan")
        print(f"{label}: coverage {cov:.1%}, mean fwd ret {m:.2%}")
    return panel


def main() -> None:
    panel = pd.read_parquet(config.PROCESSED / "signal_qio_panel.parquet")
    tickers = sorted(panel["ticker"].dropna().unique().tolist())
    print(f"{len(tickers)} tickers, {len(panel):,} obs")

    prices = download_prices(tickers)
    sp = download_benchmark()

    # Keep only tickers present in the price matrix
    have = set(prices.columns)
    missing = [t for t in tickers if t not in have]
    if missing:
        print(f"warning: {len(missing)} tickers missing from price data")
        print(" ", missing[:20])

    panel = compute_horizon_returns(panel, prices, sp)

    out = config.PROCESSED / "analysis_panel.parquet"
    panel.to_parquet(out)
    print(f"\nWrote {out} ({len(panel):,} rows)")


if __name__ == "__main__":
    main()
