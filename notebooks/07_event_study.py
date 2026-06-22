"""Step 7: Event study — 'obvious mispricing' events (upside_pct>=0.9 & QIO>=0.7).

Verifies the META / NVDA / AMZN motivating examples against the sample
and reports forward-return distributions vs. base rate.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

import config


def main() -> None:
    panel = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")

    events = panel[
        (panel["upside_pct"] >= config.UPSIDE_PCT_HIGH)
        & (panel["qio"] >= config.QIO_HIGH_THRESHOLD)
        & panel["pt_std"].notna()
    ].copy()

    n_years = 2024 - 2010 + 1
    print(f"Total events: {len(events):,} (~{len(events)/n_years:.0f}/year)")
    print(f"Avg raw upside at signal: {events['upside_raw'].mean():.1%}")
    print(f"Avg upside_pct at signal: {events['upside_pct'].mean():.2f}")

    for label in config.HORIZONS.keys():
        col = f"fwd_return_{label}"
        if col not in events.columns:
            continue
        e = events[col].dropna()
        base = panel[col].dropna()
        if len(e) == 0 or len(base) == 0:
            continue
        print(f"\n{label}:")
        print(
            f"  Events:    mean={e.mean():.1%} "
            f"pct_pos={(e > 0).mean():.1%}  N={len(e)}"
        )
        print(
            f"  Base rate: mean={base.mean():.1%} "
            f"pct_pos={(base > 0).mean():.1%}"
        )
        print(f"  Lift:      {(e.mean() - base.mean()) * 10000:.0f} bps")

    top20 = events.nlargest(20, "upside_pct")[
        [
            "ticker", "date", "upside_raw", "upside_pct", "qio",
            "fwd_return_6m", "fwd_return_12m",
        ]
    ]
    print("\nTOP 20 EVENTS:")
    print(top20.to_string(index=False))

    events.to_parquet(config.PROCESSED / "mispricing_events.parquet")
    top20.to_csv(
        config.OUTPUT_DIR / "tables" / "table3_top_events.csv", index=False
    )

    # Verify motivating examples: META Q2 2022, NVDA Q4 2022, AMZN Q3 2022
    print("\nMOTIVATING EXAMPLES (closest observation):")
    for tkr, target in [
        ("META", pd.Timestamp("2022-06-30")),
        ("NVDA", pd.Timestamp("2022-12-31")),
        ("AMZN", pd.Timestamp("2022-09-30")),
    ]:
        pool = panel[panel["ticker"] == tkr].copy()
        if pool.empty:
            print(f"  {tkr}: no data")
            continue
        pool["gap"] = (pool["date"] - target).abs()
        row = pool.nsmallest(1, "gap").iloc[0]
        print(
            f"  {tkr} @ {row['date'].date()}: "
            f"upside_raw={row['upside_raw']:.1%}, "
            f"upside_pct={row['upside_pct']:.2f}, "
            f"qio={row['qio']:.2f}, "
            f"fwd12m={row['fwd_return_12m']:.1%}"
        )

    # Motivating examples figure
    pt_panel = pd.read_parquet(
        config.RAW_DIR / "lseg_price_targets" / "price_targets_panel.parquet"
    )
    pt_panel["date"] = pd.to_datetime(pt_panel["date"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    examples = [
        ("META", "2021-01-01", "2024-06-01"),
        ("NVDA", "2022-01-01", "2024-12-01"),
        ("AMZN", "2022-01-01", "2024-06-01"),
    ]
    for ax, (tkr, start, end) in zip(axes, examples):
        d = pt_panel[
            (pt_panel["ticker"] == tkr)
            & (pt_panel["date"] >= start)
            & (pt_panel["date"] <= end)
        ].sort_values("date")
        if d.empty:
            ax.set_title(f"{tkr} (no data)")
            continue
        ax.plot(d["date"], d["price_close"], "b-", label="Price", lw=2)
        ax.plot(d["date"], d["pt_mean"], "r--", label="Consensus Target", lw=2)
        ax.fill_between(
            d["date"],
            d["price_close"],
            d["pt_mean"],
            where=d["pt_mean"] > d["price_close"],
            alpha=0.15,
            color="green",
            label="Upside Gap",
        )
        ax.set_title(tkr, fontsize=12)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle(
        "Price vs Analyst Consensus Target: Motivating Examples",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    out = config.OUTPUT_DIR / "figures" / "figure2_motivating_examples.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
