"""Re-score existing robustness table with a more useful verdict column.

CONSISTENT  = same sign as baseline AND |alpha| in [0.5x, 2x] of baseline.
STRONGER    = same sign AND |alpha| > 2x baseline.
WEAKER      = same sign AND |alpha| < 0.5x baseline.
OPPOSITE    = opposite sign.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


BASELINE_BPS = 489.79  # from Step 4


def verdict(a: float) -> str:
    if np.isnan(a):
        return "UNDEFINED"
    if np.sign(a) != np.sign(BASELINE_BPS):
        return "OPPOSITE"
    ratio = abs(a) / abs(BASELINE_BPS)
    if ratio < 0.5:
        return "WEAKER"
    if ratio > 2.0:
        return "STRONGER"
    return "CONSISTENT"


def main() -> None:
    path = config.OUTPUT_DIR / "tables" / "table4_robustness.csv"
    df = pd.read_csv(path)
    df["verdict"] = df["alpha_bps"].apply(verdict)
    # Preserve the placebo note
    placebo_mask = df["rc"] == "RC8"
    df.loc[placebo_mask, "verdict"] = "PLACEBO (baseline in 92th pctile)"
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
