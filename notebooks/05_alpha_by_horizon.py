"""Step 5: FF5+MOM alpha of the Q5_HIGH - Q5_LOW spread at 3/6/12/24m horizons.

Output: data/outputs/tables/table2_alpha_by_horizon.csv

Cumulative-window control with ownership from 30 June. The paper's
tables come from notebooks 10-13, which use ownership from 15 August.
"""
from __future__ import annotations

import pandas as pd

import config
from src.analysis.double_sort import (
    HORIZON_MONTHS,
    double_sort,
    load_factors,
    long_short_spread,
    regress_alpha,
)


def main() -> None:
    panel = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    factors = load_factors()

    rows = []
    for label in config.HORIZONS.keys():
        ds_h = double_sort(panel, return_col=f"fwd_return_{label}")
        spread = long_short_spread(ds_h)
        if len(spread) < 10:
            continue
        r = regress_alpha(spread, factors, horizon_months=HORIZON_MONTHS[label])
        raw_bps = float(spread.mean() * 10000 * (12.0 / HORIZON_MONTHS[label]))
        rows.append(
            {
                "horizon": label,
                "n_obs": int(len(spread)),
                "raw_spread_bps_ann": raw_bps,
                "alpha_bps_ann": r["alpha_bps"],
                "t_stat": r["t_stat"],
                "n_months": r["n"],
                "r2": r["r2"],
            }
        )

    h_df = pd.DataFrame(rows)
    print("ALPHA BY HOLDING PERIOD (Q5 HIGH - Q5 LOW, FF5+MOM, HAC NW(6))")
    print(h_df.to_string(index=False))
    h_df.to_csv(
        config.OUTPUT_DIR / "tables" / "table2_alpha_by_horizon.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
