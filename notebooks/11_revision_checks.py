"""Items 8, 9, 10 of the revision: dates, prices, events, panel regression.

Outputs (aggregates only) in data/outputs/revision/.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config
from src.analysis.double_sort import double_sort
from src.analysis.revision_specs import OUT, Data, legs

warnings.filterwarnings("ignore", category=RuntimeWarning)


def date_grouping(d: Data) -> None:
    p = d.panels["15aug"]
    p = p[p["has_price"]].dropna(subset=["upside_pct", "qio"])
    rows = []
    for by in ("date", "quarter"):
        if by == "date":
            key = p["date"]
            q = p.assign(key=key)
        else:
            q = p.assign(key=p["date"].dt.to_period("Q").astype(str))
            q = q.sort_values("date").drop_duplicates(["key", "ticker"], keep="last")
        size = q.groupby("key").size()
        used = size[size >= 30].index
        kept = q[q["key"].isin(used)]
        cells = []
        for _, g in kept.groupby("key"):
            try:
                u = pd.qcut(g["upside_pct"], 5, labels=False)
                o = pd.qcut(g["qio"], 3, labels=False)
            except ValueError:
                continue
            cells.append(((u == 4) & (o == 2)).sum())
            cells.append(((u == 4) & (o == 0)).sum())
        rows.append(
            {
                "grouping": by,
                "groups": len(size),
                "groups_used": len(used),
                "months_used": kept["date"].dt.to_period("M").nunique(),
                "obs_in": len(q),
                "obs_used": len(kept),
                "share_lost": round(1 - len(kept) / len(q), 3),
                "median_group_size": float(size[used].median()),
                "traded_cell_median": float(np.median(cells)),
                "traded_cell_min": int(np.min(cells)),
                "traded_cell_p10": float(np.percentile(cells, 10)),
                "traded_cell_under5_share": round(float(np.mean(np.array(cells) < 5)), 3),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "date_grouping.csv", index=False)
    print(out.T.to_string())


def price_coverage(d: Data) -> None:
    hist = pd.read_csv(config.RAW_DIR / "sp500_constituents" / "sp500_history.csv")
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values("date").set_index("date")["tickers"]
    months = pd.date_range("2010-01-31", "2024-12-31", freq="M")
    priced = d.returns.notna()
    signals = set(
        pd.read_parquet(config.PROCESSED / "signal_panel.parquet")["ticker"].astype(str)
    )
    last_seen: dict[str, pd.Timestamp] = {}
    rows = []
    for m in months:
        members = hist.asof(m).split(",")
        for t in members:
            t = t.strip()
            last_seen[t] = m
            ok = t in priced.columns and bool(priced.at[m, t])
            rows.append((m.year, t, ok, t in signals))
    df = pd.DataFrame(rows, columns=["year", "ticker", "priced", "has_signal"])
    final = {t.strip() for t in hist.iloc[-1].split(",")}
    df["left_index"] = ~df["ticker"].isin(final)

    by_year = df.groupby("year").agg(
        member_months=("priced", "size"), share_without_price=("priced", "mean"),
        share_without_signal=("has_signal", "mean"),
    )
    by_year[["share_without_price", "share_without_signal"]] = (
        1 - by_year[["share_without_price", "share_without_signal"]]
    ).round(3)
    by_year.to_csv(OUT / "price_coverage_by_year.csv")

    t = df.groupby("ticker").agg(
        months=("priced", "size"), priced=("priced", "mean"),
        left=("left_index", "first"), signal=("has_signal", "first"),
    )
    grp = t.assign(group=np.where(t["left"], "left the index", "still in the index"))
    summary = grp.groupby("group").agg(
        tickers=("priced", "size"),
        no_price_at_all=("priced", lambda x: int((x == 0).sum())),
        partial=("priced", lambda x: int(((x > 0) & (x < 1)).sum())),
        no_signal=("signal", lambda x: int((~x).sum())),
    )
    mm = df.groupby("left_index")["priced"].mean()
    # prices were only requested for tickers that have an LSEG price target
    have_column = d.returns.notna().any()
    summary["signal_but_no_price"] = [
        int((g_t.signal & ~g_t.index.isin(have_column[have_column].index)).sum())
        for _, g_t in grp.groupby("group")
    ]
    summary["member_months_without_price"] = [
        round(1 - mm[g == "left the index"], 3) for g in summary.index
    ]
    summary.to_csv(OUT / "price_coverage_summary.csv")
    t[(t["priced"] == 0)].reset_index()[["ticker", "months", "left"]].to_csv(
        OUT / "tickers_without_any_price.csv", index=False
    )
    print(summary.to_string())
    print("overall member-months without price", round(1 - df.priced.mean(), 3))
    print(by_year.loc[[2010, 2013, 2016, 2019, 2022, 2024]].to_string())

    # sortable signal rows that drop because the price is missing
    p = d.panels["15aug"].dropna(subset=["upside_pct", "qio"])
    miss = p[~p["has_price"]]
    print("signal rows without entry price", len(miss), "of", len(p))
    q = p.assign(
        u=p.groupby("date")["upside_pct"].rank(pct=True),
        o=p.groupby("date")["qio"].rank(pct=True),
    )
    conc = q.groupby([pd.cut(q["u"], [0, 0.8, 1], labels=["u_q1_q4", "u_q5"]),
                      pd.cut(q["o"], [0, 1 / 3, 2 / 3, 1], labels=["qio_low", "qio_med", "qio_high"])])
    conc = (1 - conc["has_price"].mean()).round(3)
    conc.rename("share_without_entry_price").to_csv(OUT / "price_missing_by_cell.csv")
    print(conc.to_string())


def events_and_turnover(d: Data) -> None:
    ret = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    ret = ret[["date", "ticker", "fwd_return_6m", "fwd_return_12m"]].drop_duplicates(
        ["date", "ticker"]
    )
    ret["ticker"] = ret["ticker"].astype(str)
    ret["date"] = ret["date"].astype("datetime64[ns]")
    rows = []
    for lag, panel in d.panels.items():
        p = panel.merge(ret, on=["date", "ticker"], how="left")
        # the paper also requires positive raw upside; 07_event_study.py does not
        ev = p[(p.upside_pct >= 0.9) & (p.qio >= 0.7) & p.pt_std.notna()
               & (p.upside_raw > 0)]
        r = {"lag": lag, "events": len(ev), "panel_rows_with_qio": int(p.qio.notna().sum()),
             "avg_upside": ev.upside_raw.mean(), "avg_pct": ev.upside_pct.mean(),
             "positive_raw_upside": (ev.upside_raw > 0).mean(),
             "avg_qio": ev.qio.mean(), "distinct_dates": ev.date.nunique(),
             "events_2020": int((ev.date.dt.year == 2020).sum()),
             "events_2022": int((ev.date.dt.year == 2022).sum())}
        for h in ("6m", "12m"):
            e = ev[f"fwd_return_{h}"].dropna()
            base = p[f"fwd_return_{h}"].dropna()
            r[f"events_mean_{h}"] = e.mean()
            r[f"base_mean_{h}"] = base.mean()
            r[f"lift_bps_{h}"] = (e.mean() - base.mean()) * 1e4
            r[f"events_positive_{h}"] = (e > 0).mean()
            # equal weight per calendar quarter instead of per event
            qq = lambda x: x.groupby(x.date.dt.to_period("Q"))[f"fwd_return_{h}"].mean()
            diff = (qq(ev) - qq(p)).dropna()
            m = sm.OLS(diff, np.ones(len(diff))).fit(
                cov_type="HAC", cov_kwds={"maxlags": 4})
            r[f"quarter_weighted_lift_bps_{h}"] = m.params.iloc[0] * 1e4
            r[f"quarter_weighted_t_{h}"] = m.tvalues.iloc[0]
        ll = legs(panel)
        by_q = {}
        for date, long, _ in ll:
            by_q.setdefault(date.to_period("Q"), set()).update(long)
        qs = sorted(by_q)
        new = [len(by_q[b] - by_q[a]) / len(by_q[b]) for a, b in zip(qs, qs[1:])]
        r["long_leg_annual_turnover_quarterly"] = float(np.mean(new) * 4)
        rows.append(r)
    out = pd.DataFrame(rows).set_index("lag").T
    out.to_csv(OUT / "events_and_turnover.csv")
    print(out.to_string())


def panel_regression(d: Data) -> None:
    """Rebuild of Table 3a (no generator in the repository)."""
    a = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    px = d.prices
    trail = (px / px.shift(252) - 1).stack().rename("trail").reset_index()
    trail.columns = ["date", "ticker", "trail"]
    a = a.assign(date=a["date"].astype("datetime64[ns]"), ticker=a["ticker"].astype(str))
    trail["date"] = trail["date"].astype("datetime64[ns]")
    trail["ticker"] = trail["ticker"].astype(str)
    a = pd.merge_asof(a.sort_values("date"), trail.sort_values("date"), on="date", by="ticker")
    rows = []
    for lag, panel in d.panels.items():
        q = panel[["date", "ticker", "qio"]].drop_duplicates(["date", "ticker"])
        p = a.drop(columns="qio").merge(q, on=["date", "ticker"], how="left")
        p["log_price"] = np.log(p["price_close"].astype(float))
        p["log_std"] = np.log1p(p["pt_std"].astype(float))
        cols = ["fwd_return_6m", "upside_pct", "qio", "log_price", "trail", "log_std"]
        p = p.dropna(subset=cols).copy()
        for c in ("upside_pct", "qio"):
            p["z_" + c] = (p[c] - p[c].mean()) / p[c].std()
        p["inter"] = p["z_upside_pct"] * p["z_qio"]
        base = ["z_upside_pct", "z_qio", "inter"]
        ctrl = base + ["log_price", "trail", "log_std"]
        firm = pd.factorize(p["ticker"])[0]
        quarter = pd.factorize(p["date"].dt.to_period("Q"))[0]
        y = p["fwd_return_6m"].astype(float)
        for spec, x, fe in (("1_pooled", base, ()), ("2_controls", ctrl, ()),
                            ("3_time_fe", ctrl, (quarter,)),
                            ("4_firm_time_fe", ctrl, (firm, quarter))):
            yy, X = y.to_numpy(), p[x].astype(float).to_numpy()
            M = np.column_stack([yy, X])
            if fe:
                for _ in range(50):
                    for g in fe:
                        M = M - pd.DataFrame(M).groupby(g).transform("mean").to_numpy()
                groups = np.column_stack([firm, quarter])
                Xd = M[:, 1:]
            else:
                groups = firm
                Xd = sm.add_constant(M[:, 1:])
            m = sm.OLS(M[:, 0], Xd).fit(cov_type="cluster", cov_kwds={"groups": groups})
            names = x if fe else ["const"] + x
            resid = M[:, 0] - M[:, 0].mean()
            r2 = 1 - (m.resid ** 2).sum() / (resid ** 2).sum()
            for name, b, t in zip(names, m.params, m.tvalues):
                rows.append({"lag": lag, "spec": spec, "variable": name,
                             "coef": b, "t": t, "n": int(m.nobs), "r2": r2})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "panel_regression.csv", index=False)
    print(out[out.variable == "inter"].round(3).to_string(index=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = Data()
    for fn in (date_grouping, price_coverage, events_and_turnover, panel_regression):
        print(f"\n== {fn.__name__} ==")
        fn(d)


if __name__ == "__main__":
    main()
