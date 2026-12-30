"""Every corrected alpha.

Output: data/outputs/revision/alphas.csv (aggregates only).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.analysis.revision_specs import OUT, Data, both, legs

warnings.filterwarnings("ignore", category=RuntimeWarning)


def main() -> None:
    d = Data()
    rows = []

    def add(lag, check, ll, horizons=(6, 12), long_only=False, nw=6):
        for h in horizons:
            for r in both(d, ll, h, long_only=long_only, nw_lags=nw):
                rows.append(
                    {"lag": lag, "check": check, "nw_lags": nw, "dates": len(ll), **r}
                )

    for lag, p in d.panels.items():
        year = p["date"].dt.year
        base = legs(p)
        add(lag, "main", base, horizons=(3, 6, 12, 24))
        add(lag, "leg_long_q5_high", legs(p, short=None), long_only=True)
        add(lag, "leg_short_q5_low", legs(p, long=(5, 1), short=None), long_only=True)
        add(lag, "single_upside_q5_q1", legs(p, long=(5, None), short=(1, None)))
        add(lag, "single_qio_high_low", legs(p, long=(None, 3), short=(None, 1)))
        add(lag, "q1_spread", legs(p, long=(1, 3), short=(1, 1)))
        add(lag, "q1_high_qio", legs(p, long=(1, 3), short=None), long_only=True)
        add(lag, "q1_low_qio", legs(p, long=(1, 1), short=None), long_only=True)

        add(lag, "RC1_raw_upside", legs(p, upside_col="upside_raw"))
        add(lag, "RC2_qio_quintiles", legs(p, n_q=5, long=(5, 5), short=(5, 1)))
        add(lag, "RC3_ptstd_ge_median", legs(p[p["pt_std"] >= p["pt_std"].median()]))
        initial = p["ticker"].str[0]
        demeaned = p["upside_pct"] - p.groupby(["date", initial])["upside_pct"].transform("mean")
        add(lag, "RC5_withdrawn_ticker_initial", legs(p.assign(u_dm=demeaned), upside_col="u_dm"))
        add(lag, "RC9_withdrawn_holder_count", legs(p, qio_col="n_qix_holders"))

        add(lag, "sub_2010_2016", legs(p[year <= 2016]))
        add(lag, "sub_2017_2024", legs(p[year >= 2017]))
        for name, drop in (("2020", [2020]), ("2022", [2022]),
                           ("2020_2022", [2020, 2022]), ("2023", [2023])):
            add(lag, f"jackknife_drop_{name}", legs(p[~year.isin(drop)]))
        for end in range(2014, 2025):
            add(lag, f"rolling_{end - 4}_{end}", legs(p[year.between(end - 4, end)]))
        for nw in (0, 3, 9, 12, 18):
            add(lag, "nw_sensitivity", base, nw=nw)
        add(lag, "quarterly_sort", legs(p, by="quarter"))

    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "alphas.csv", index=False)
    print(f"Wrote {len(out)} rows")


if __name__ == "__main__":
    main()
