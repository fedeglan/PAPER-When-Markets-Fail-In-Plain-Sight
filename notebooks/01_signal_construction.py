"""Step 1: Build the signal panel.

Inputs : data/raw/lseg_price_targets/price_targets_panel.parquet
         data/raw/sp500_constituents/sp500_history.csv
Output : data/processed/signal_panel.parquet
"""
from __future__ import annotations

import pandas as pd

import config
from src.analysis.signal_builder import (
    apply_quality_filters,
    compute_relative_upside,
    load_sp500_history,
    is_sp500_member_vec,
)


def main() -> None:
    pt = pd.read_parquet(
        config.RAW_DIR / "lseg_price_targets" / "price_targets_panel.parquet"
    )
    pt["date"] = pd.to_datetime(pt["date"])
    n0 = len(pt)

    pt_clean = apply_quality_filters(pt)
    print(
        f"After quality filter: {len(pt_clean):,} "
        f"({len(pt_clean) / n0:.1%} of raw)"
    )

    sp500 = load_sp500_history()
    pt_clean["in_sp500"] = is_sp500_member_vec(
        pt_clean["ticker"], pt_clean["date"], sp500
    )
    pt_sp500 = pt_clean[pt_clean["in_sp500"]].copy()
    print(
        f"After S&P 500 filter: {len(pt_sp500):,}, "
        f"{pt_sp500['ticker'].nunique()} tickers"
    )

    pt_sp500 = compute_relative_upside(pt_sp500)

    print("\nupside_pct summary:")
    print(pt_sp500["upside_pct"].describe())
    print("\nObs by year:")
    print(pt_sp500.groupby(pt_sp500["date"].dt.year).size())

    out = config.PROCESSED / "signal_panel.parquet"
    pt_sp500.to_parquet(out)
    print(f"\nWrote {out} ({len(pt_sp500):,} rows)")


if __name__ == "__main__":
    main()
