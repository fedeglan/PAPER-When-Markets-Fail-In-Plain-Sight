"""Step 9: Summarise the paper's results in master_results_summary.txt.

Reads data/outputs/revision/ only. Run after notebooks 10-13.
"""
from __future__ import annotations

import pandas as pd

import config
from src.analysis.revision_specs import OUT

CHECKS = [
    ("RC1_raw_upside", "raw upside, no percentile rank"),
    ("RC2_qio_quintiles", "QIO quintiles instead of terciles"),
    ("RC3_ptstd_ge_median", "price-target dispersion >= median"),
    ("RC5_withdrawn_ticker_initial", "ticker-initial sector proxy (invalid)"),
    ("RC9_withdrawn_holder_count", "raw quasi-indexer holder count"),
    ("sub_2010_2016", "signal years 2010-2016"),
    ("sub_2017_2024", "signal years 2017-2024"),
    ("quarterly_sort", "signals pooled by calendar quarter"),
]


def main() -> None:
    alphas = pd.read_csv(OUT / "alphas.csv")
    alphas = alphas[(alphas.lag == "15aug") & (alphas.nw_lags == 6)]
    alphas = alphas.set_index(["check", "method", "horizon"])
    placebo = pd.read_csv(OUT / "placebo_summary.csv")
    placebo = placebo[placebo.lag == "15aug"].set_index(["method", "horizon"])

    def cell(check, method, h):
        r = alphas.loc[(check, method, h)]
        return f"{r.alpha_bps:>7.0f} (t = {r.t_stat:>5.2f})"

    lines = [
        "MASTER RESULTS SUMMARY",
        config.PAPER_TITLE,
        "",
        "Q5 High-QIO minus Q5 Low-QIO. FF5+MOM alpha in bps per year, Newey-West(6).",
        "Ownership from 15 August. Primary: calendar time, 6 months.",
        "The horizon was not pre-registered.",
        "",
        f"{'Horizon':<10}{'Calendar time':>22}{'Cumulative window':>22}",
    ]
    for h in (3, 6, 12, 24):
        lines.append(
            f"{str(h) + 'm':<10}{cell('main', 'calendar', h):>22}"
            f"{cell('main', 'cumulative', h):>22}"
        )
    lines += ["", "Placebo, 500 permutations, one-sided p:"]
    for h in (6, 12):
        lines.append(
            f"{str(h) + 'm':<10}{placebo.loc[('calendar', h)].p_one_sided:>22.3f}"
            f"{placebo.loc[('cumulative', h)].p_one_sided:>22.3f}"
        )
    lines += ["", f"{'Calendar-time robustness':<42}{'6 months':>22}{'12 months':>22}"]
    for check, label in CHECKS:
        lines.append(
            f"{label:<42}{cell(check, 'calendar', 6):>22}{cell(check, 'calendar', 12):>22}"
        )

    text = "\n".join(lines) + "\n"
    (config.OUTPUT_DIR / "master_results_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
