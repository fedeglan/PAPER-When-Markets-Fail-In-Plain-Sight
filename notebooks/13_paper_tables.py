"""Write the paper's tables and figure 3 from data/outputs/revision/.

Run after notebooks 10, 11 and 12. Every number in paper/tables/ comes from
here; nothing is typed by hand.
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.analysis.revision_specs import OUT, Data, alpha_calendar, legs

warnings.filterwarnings("ignore")
PAPER = config.OUTPUT_DIR.parents[1] / "paper"
TABLES = PAPER / "tables"

ALPHAS = pd.read_csv(OUT / "alphas.csv")


def get(check, h, method="calendar", lag="15aug", nw=6):
    r = ALPHAS[(ALPHAS.lag == lag) & (ALPHAS.check == check) & (ALPHAS.horizon == h)
               & (ALPHAS.method == method) & (ALPHAS.nw_lags == nw)]
    if len(r) != 1:
        raise KeyError((check, h, method, lag, nw, len(r)))
    return r.iloc[0]


def num(x, d=0):
    if pd.isna(x):
        return "--"
    s = f"{abs(x):,.{d}f}".replace(",", "{,}")
    return f"$-{s}$" if x < 0 and s.strip("0.{,}") else s


def pair(r):
    return f"{num(r.alpha_bps)} & {num(r.t_stat, 2)}"


def table(name, caption, label, spec, head, rows, notes):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (TABLES / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n"
        f"\\caption{{{caption}\\label{{{label}}}}}\n"
        "\\begin{threeparttable}\n\\small\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}\n\\begin{tablenotes}\n\\small\n"
        f"\\item \\textit{{Notes:}} {notes}\n"
        "\\end{tablenotes}\n\\end{threeparttable}\n\\end{table}\n"
    )


def four_quadrants():
    c = pd.read_csv(OUT / "cell_means.csv")
    c = c[c.lag == "15aug"]
    rows = []
    for q, name in zip(range(1, 6), ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]):
        cells = []
        for h in (6, 12):
            g = c[(c.horizon == h) & (c.upside_q == q)].set_index("qio_t").mean_return * 100
            cells += [f"{g[k]:.1f}\\%" for k in ("LOW", "MED", "HIGH")]
        rows.append(" & ".join([name, *cells]))
    table(
        "table1_four_quadrants",
        "Average forward return by upside quintile and QIO tercile",
        "tab:fourquadrants", "lcccccc",
        " & \\multicolumn{3}{c}{6 months: QIO tercile} & "
        "\\multicolumn{3}{c}{12 months: QIO tercile} \\\\\n"
        "Upside quintile & Low & Med. & High & Low & Med. & High \\\\",
        rows,
        "Raw equal-weighted forward returns, not annualised and not factor-adjusted. "
        "Stocks are sorted at each signal date with at least 30 stocks; cells are averaged "
        "across those dates. Ownership is used from 15 August.",
    )


def by_horizon():
    rows = []
    for h in (3, 6, 12, 24):
        a, b = get("main", h), get("main", h, "cumulative")
        rows.append(f"{h} months & {pair(a)} & {num(a.r2, 3)} & {int(a.n)} & "
                    f"{pair(b)} & {int(b.n)}")
    table(
        "table2_alpha_by_horizon", "Alpha of the interaction spread by holding period",
        "tab:alphabyhorizon", "lrrrrrrr",
        " & \\multicolumn{4}{c}{Calendar-time (primary)} & "
        "\\multicolumn{3}{c}{Cumulative window (control)} \\\\\n"
        "Holding & $\\alpha$ & $t$ & $R^2$ & months & $\\alpha$ & $t$ & obs. \\\\",
        rows,
        "Q5 High-QIO minus Q5 Low-QIO. $\\alpha$ in basis points per year, Fama--French "
        "five factors plus momentum, Newey--West with 6 lags. Calendar-time: monthly return "
        "of overlapping cohorts on same-month factors. Control: cumulative return of each "
        "signal month on factors compounded over the same window. The 6-month horizon is "
        "the primary one; it was not pre-registered.",
    )


def robustness():
    RC5, RC9 = (ALPHAS.check[ALPHAS.check.str.startswith(p)].iloc[0] for p in ("RC5", "RC9"))
    specs = [
        ("Primary specification", "main"),
        ("RC1: raw upside, no percentile rank", "RC1_raw_upside"),
        ("RC2: QIO quintiles instead of terciles", "RC2_qio_quintiles"),
        ("RC3: price-target dispersion $\\geq$ median", "RC3_ptstd_ge_median"),
        ("RC5: ticker-initial sector proxy (invalid)", RC5),
        ("RC9: raw quasi-indexer holder count", RC9),
        ("RC7: signal years 2010--2016", "sub_2010_2016"),
        ("RC7: signal years 2017--2024", "sub_2017_2024"),
        ("Signals pooled by calendar quarter", "quarterly_sort"),
    ]
    rows = [f"{t} & {pair(get(k, 6))} & {pair(get(k, 12))}" for t, k in specs]
    d = Data()
    t = pd.DataFrame([turnover(d, 6), turnover(d, 12)])
    t.to_csv(OUT / "calendar_turnover.csv", index=False)
    net = [get("main", h).alpha_bps - c for h, c in zip((6, 12), t.cost_bps_per_year)]
    rows.append(f"RC10: net of trading costs & {num(net[0])} & -- & {num(net[1])} & --")
    p = d.panels["15aug"].drop_duplicates(["date", "ticker"])
    one = [alpha_calendar(d, legs(p), h) for h in (6, 12)]
    pd.DataFrame([{"horizon": h, "alpha_bps": r["alpha_bps"], "t_stat": r["t_stat"]}
                  for h, r in zip((6, 12), one)]).to_csv(OUT / "dedup_check.csv", index=False)
    rows.append("One row per ticker and date & " + " & ".join(
        f"{num(r['alpha_bps'])} & {num(r['t_stat'], 2)}" for r in one))
    old6 = get("main", 6, lag="30jun")
    old12 = get("main", 12, lag="30jun")
    rows.append(f"Ownership from 30 June (not tradable) & {pair(old6)} & {pair(old12)}")
    table(
        "table4_robustness", "Robustness of the interaction spread", "tab:robustness",
        "p{6.2cm}rrrr",
        " & \\multicolumn{2}{c}{6 months} & \\multicolumn{2}{c}{12 months} \\\\\n"
        "Specification & $\\alpha$ & $t$ & $\\alpha$ & $t$ \\\\",
        rows,
        "Calendar-time alpha in basis points per year; Newey--West(6). All checks that "
        "were run are shown, including two that are not informative: RC5 used the ticker's "
        "first letter as a sector, and RC9 ranks on holder counts, which scale with firm "
        "size. RC6 repeats the primary calculation and the placebo (RC8) is reported in "
        "the text. RC10 subtracts 20 bps per trade at the turnover of each leg.",
    )


def nw_table():
    rows = []
    for nw in (0, 3, 6, 9, 12, 18):
        check = "main" if nw == 6 else "nw_sensitivity"
        rows.append(f"{nw} & {pair(get(check, 6, nw=nw))} & {pair(get(check, 12, nw=nw))}")
    table(
        "tableA1_nw_sensitivity", "Newey--West lag sensitivity for the interaction spread",
        "tab:nwsens", "crrrr",
        " & \\multicolumn{2}{c}{6 months} & \\multicolumn{2}{c}{12 months} \\\\\n"
        "NW lags & $\\alpha$ & $t$ & $\\alpha$ & $t$ \\\\",
        rows,
        "Calendar-time alpha in basis points per year. The lag choice changes only the "
        "standard error.",
    )


def jackknife():
    specs = [("Full sample", "main"), ("Drop 2020", "jackknife_drop_2020"),
             ("Drop 2022", "jackknife_drop_2022"),
             ("Drop 2020 and 2022", "jackknife_drop_2020_2022"),
             ("Drop 2023", "jackknife_drop_2023")]
    rows = [f"{t} & {pair(get(k, 6))} & {pair(get(k, 12))}" for t, k in specs]
    table(
        "table_jackknife", "Dropping signal years", "tab:jackknife", "lrrrr",
        " & \\multicolumn{2}{c}{6 months} & \\multicolumn{2}{c}{12 months} \\\\\n"
        "Sample & $\\alpha$ & $t$ & $\\alpha$ & $t$ \\\\",
        rows,
        "Calendar-time alpha in basis points per year; Newey--West(6). A dropped year "
        "removes the signals formed in that year.",
    )


def events():
    e = pd.read_csv(OUT / "events_and_turnover.csv", index_col=0)["15aug"]
    base = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    qio = Data().panels["15aug"]["qio"].mean()
    rows = [
        f"Observations & {num(e.events)} & {num(len(base))}",
        f"Average raw upside & {e.avg_upside:.1%} & {base.upside_raw.mean():.1%}",
        f"Average upside percentile & {e.avg_pct:.2f} & {base.upside_pct.mean():.2f}",
        f"Average QIO & {e.avg_qio:.2f} & {qio:.2f}",
    ]
    for h in ("6m", "12m"):
        col = base[f"fwd_return_{h}"].dropna()
        rows += [
            f"Mean {h[:-1]}-month forward return & {e[f'events_mean_{h}']:.1%} & "
            f"{e[f'base_mean_{h}']:.1%}",
            f"Fraction positive, {h[:-1]} months & {e[f'events_positive_{h}']:.1%} & "
            f"{(col > 0).mean():.1%}",
        ]
    rows = [r.replace("%", "\\%") for r in rows]
    table(
        "table3_event_study", "Event study: joint-signal episodes", "tab:events", "lrr",
        " & Events & All observations \\\\",
        rows,
        "Events satisfy upside percentile $\\geq 0.90$, QIO $\\geq 0.70$ and positive raw "
        "upside, with ownership from 15 August. Returns are raw and weighted by event. "
        "Weighting each calendar quarter equally, the event portfolio minus the panel "
        f"earns {num(e.quarter_weighted_lift_bps_6m)} bps over 6 months "
        f"($t = {e.quarter_weighted_t_6m:.2f}$) and "
        f"{num(e.quarter_weighted_lift_bps_12m)} bps over 12 months "
        f"($t = {e.quarter_weighted_t_12m:.2f}$), Newey--West(4).",
    )


def panel_table():
    p = pd.read_csv(OUT / "panel_regression.csv")
    p = p[p.lag == "15aug"].set_index(["spec", "variable"])
    specs = ["1_pooled", "2_controls", "3_time_fe", "4_firm_time_fe"]
    names = [("z_upside_pct", "Upside percentile ($z$)"), ("z_qio", "QIO ($z$)"),
             ("inter", "Upside $\\times$ QIO"), ("log_price", "Log price"),
             ("trail", "Trailing 12-month return"), ("log_std", "Log(1 + target dispersion)")]
    rows = []
    for var, label in names:
        coefs, ts = [], []
        for s in specs:
            if (s, var) in p.index:
                r = p.loc[(s, var)]
                coefs.append(f"${r.coef:+.4f}$")
                ts.append(f"$({r.t:.2f})$")
            else:
                coefs.append("")
                ts.append("")
        rows += [" & ".join([label, *coefs]), " & ".join(["", *ts])]
    rows += ["\\midrule", "Firm fixed effects & No & No & No & Yes",
             "Quarter fixed effects & No & No & Yes & Yes",
             "Standard errors clustered by & firm & firm & firm, quarter & firm, quarter",
             " & ".join(["Observations"] + [num(p.loc[(s, "inter")].n) for s in specs]),
             " & ".join(["$R^2$ (within, when FE)"]
                        + [f"{p.loc[(s, 'inter')].r2:.3f}" for s in specs])]
    table(
        "table3a_panel_regression",
        "Panel regression of 6-month forward returns on the upside $\\times$ QIO interaction",
        "tab:panel", "lcccc", " & (1) & (2) & (3) & (4) \\\\", rows,
        "Dependent variable: raw 6-month forward return; $t$-statistics in parentheses. "
        "No factor adjustment. Overlapping 6-month returns are handled only through "
        "clustering.",
    )


def turnover(d: Data, h: int) -> float:
    """Annual trading cost (bps) of the h-month calendar-time spread.

    One-way turnover per leg, 20 bps per trade, so 40 bps per unit turned over.
    """
    ll = legs(d.panels["15aug"])
    out = {}
    for side, k in (("long", 1), ("short", 2)):
        cohorts: dict = {}
        for item in ll:
            month = item[0].to_period("M")
            w_date = pd.Series(1 / len(item[k]), index=item[k]).groupby(level=0).sum()
            cohorts.setdefault(month, []).append(w_date)
        cohorts = {m: pd.concat(v, axis=1).fillna(0).mean(axis=1) for m, v in cohorts.items()}
        months = pd.period_range(min(cohorts) + 1, max(cohorts) + h, freq="M")
        w = {}
        for m in months:
            active = [cohorts[c] for c in cohorts if 1 <= (m - c).n <= h]
            if active:
                w[m] = pd.concat(active, axis=1).fillna(0).mean(axis=1)
        w = pd.DataFrame(w).fillna(0).T.reindex(months).fillna(0)
        both_on = (w.sum(axis=1) > 0) & (w.sum(axis=1).shift(1) > 0)
        out[side] = float(w.diff().abs().sum(axis=1)[both_on].mean() / 2 * 12)
    cost = 40 * (out["long"] + out["short"])
    return {"horizon": h, **out, "cost_bps_per_year": cost}


def figure(d: Data):
    ends = list(range(2014, 2025))
    r = [get(f"rolling_{e - 4}_{e}", 6) for e in ends]
    q = d.panels["15aug"].dropna(subset=["qio"])
    qio = q.groupby(q.date.dt.year).qio.mean().loc[ends]
    alpha = np.array([x.alpha_bps for x in r])
    se = np.array([x.alpha_bps / x.t_stat for x in r])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.errorbar(ends, alpha, yerr=1.96 * se, color="navy", marker="o", capsize=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Last signal year of the 5-year window")
    ax.set_ylabel("6-month calendar-time alpha (bps/yr)")
    ax2 = ax.twinx()
    ax2.plot(ends, qio.values, color="firebrick", ls="--")
    ax2.set_ylabel("Mean QIO in the last year", color="firebrick")
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "figure3_rolling_alpha_vs_qio.png", dpi=300)
    plt.close(fig)


def main() -> None:
    four_quadrants()
    by_horizon()
    robustness()
    nw_table()
    jackknife()
    events()
    panel_table()
    figure(Data())
    print(pd.read_csv(OUT / "calendar_turnover.csv").to_string(index=False))

if __name__ == "__main__":
    main()
