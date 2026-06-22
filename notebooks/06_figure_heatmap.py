"""Step 6: Four-quadrant heatmap of 12m forward return by upside × QIO cell."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config
from src.analysis.double_sort import double_sort


def main() -> None:
    panel = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    ds = double_sort(panel)
    table = (
        ds.groupby(["upside_quintile", "qio_tercile"])["ret"]
        .mean()
        .unstack("qio_tercile")[["LOW", "MED", "HIGH"]]
    )
    table_pct = (table * 100).round(2)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        table_pct,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=table_pct.values.mean(),
        linewidths=0.5,
        xticklabels=["QIO Low", "QIO Med", "QIO High"],
        yticklabels=["Q1\n(Pessimism)", "Q2", "Q3", "Q4", "Q5\n(High Upside)"],
        cbar_kws={"label": "Mean 12m Forward Return (%)"},
        ax=ax,
    )
    ax.set_title(
        "Average 12m Forward Return (%) by\n"
        "Analyst Consensus Upside × Quasi-Indexer Ownership",
        fontsize=12,
        pad=15,
    )
    ax.set_xlabel("Quasi-Indexer Ownership")
    ax.set_ylabel("Relative Upside (expanding percentile)")
    ax.add_patch(
        plt.Rectangle((2, 4), 1, 1, fill=False, edgecolor="navy", lw=3)
    )
    ax.text(
        2.5, 5.4, "THE TRADE →", ha="center", color="navy",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    out = config.OUTPUT_DIR / "figures" / "figure1_four_quadrants.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
