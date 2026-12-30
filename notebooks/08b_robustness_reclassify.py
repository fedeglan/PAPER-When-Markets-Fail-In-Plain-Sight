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


def verdict(a: float, baseline: float) -> str:
    if np.isnan(a):
        return "UNDEFINED"
    if np.sign(a) != np.sign(baseline):
        return "OPPOSITE"
    ratio = abs(a) / abs(baseline)
    if ratio < 0.5:
        return "WEAKER"
    if ratio > 2.0:
        return "STRONGER"
    return "CONSISTENT"


def main() -> None:
    path = config.OUTPUT_DIR / "tables" / "table4_robustness.csv"
    df = pd.read_csv(path)
    # RC6 repeats the 12-month baseline. RC8 (placebo) keeps its own note.
    baseline = float(df.loc[df["rc"] == "RC6", "alpha_bps"].iloc[0])
    keep = df["rc"] == "RC8"
    df.loc[~keep, "verdict"] = df.loc[~keep, "alpha_bps"].apply(verdict, args=(baseline,))
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
