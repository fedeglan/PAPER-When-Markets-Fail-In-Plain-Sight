"""Step 2: Point-in-time merge of signal panel with QIO.

For each signal date, pull the most recent QIO reading (June 30 of a prior
year). Uses `merge_asof` (direction='backward') to enforce no look-ahead.

Inputs : data/processed/signal_panel.parquet
         data/processed/ownership_panel_lseg_final.parquet
Output : data/processed/signal_qio_panel.parquet
"""
from __future__ import annotations

import pandas as pd

import config


def main() -> None:
    signal = pd.read_parquet(config.PROCESSED / "signal_panel.parquet")
    qio = pd.read_parquet(config.PROCESSED / "ownership_panel_lseg_final.parquet")

    # Normalize column names to the spec's conventions
    qio = qio.rename(
        columns={
            "quasi_indexer_ownership": "qio",
            "dedicated_ownership": "dio",
            "transient_ownership": "tio",
            "n_filers": "n_qix_holders",
        }
    )
    # QIO readings dated June 30 of their formation year
    qio["qio_date"] = pd.to_datetime(
        qio["formation_year"].astype(str) + "-06-30"
    ).astype("datetime64[ns]")

    signal["date"] = signal["date"].astype("datetime64[ns]")
    signal["ticker"] = signal["ticker"].astype(str)
    qio["ticker"] = qio["ticker"].astype(str)

    left = signal.sort_values("date").reset_index(drop=True)
    right = (
        qio[["ticker", "qio_date", "qio", "dio", "tio", "n_qix_holders"]]
        .sort_values("qio_date")
        .reset_index(drop=True)
    )

    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="qio_date",
        by="ticker",
        direction="backward",
    )

    # Point-in-time sanity check: every QIO date must precede its signal date
    violations = int((merged["qio_date"] > merged["date"]).sum())
    assert violations == 0, f"{violations} point-in-time violations"

    cov = merged["qio"].notna().mean()
    print(f"QIO coverage: {cov:.1%}")
    print(merged["qio"].describe())

    out = config.PROCESSED / "signal_qio_panel.parquet"
    merged.to_parquet(out)
    print(f"\nWrote {out} ({len(merged):,} rows)")


if __name__ == "__main__":
    main()
