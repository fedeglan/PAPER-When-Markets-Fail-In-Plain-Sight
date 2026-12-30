"""500 QIO permutations within signal year, 6 and 12 months, corrected alpha.

Also writes the descriptive 5x3 cell means at both ownership lags.
Outputs (aggregates only) in data/outputs/revision/.
"""
from __future__ import annotations

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config
from src.analysis.double_sort import double_sort
from src.analysis.revision_specs import OUT, Data, alpha_calendar, alpha_cumulative, legs

N = config.N_PLACEBO_PERMUTATIONS
HORIZONS = (6, 12)
ESTIMATORS = (("calendar", alpha_calendar), ("cumulative", alpha_cumulative))
DATA: Data | None = None


def alphas(panel: pd.DataFrame) -> dict:
    ll = legs(panel)
    return {(m, h): f(DATA, ll, h)["alpha_bps"] for m, f in ESTIMATORS for h in HORIZONS}


def one(job):
    lag, i, seed = job
    rng = np.random.default_rng(seed)
    p = DATA.panels[lag].copy()
    qio = p["qio"].to_numpy().copy()
    have = ~np.isnan(qio)
    year = p["date"].dt.year.to_numpy()
    for y in np.unique(year):
        idx = np.flatnonzero((year == y) & have)
        qio[idx] = rng.permutation(qio[idx])
    p["qio"] = qio
    return [(lag, i, m, h, a) for (m, h), a in alphas(p).items()]


def init():
    global DATA
    warnings.filterwarnings("ignore")
    DATA = Data()


def cell_means() -> None:
    ret = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    cols = ["fwd_return_6m", "fwd_return_12m"]
    ret = ret[["date", "ticker", *cols]].drop_duplicates(["date", "ticker"])
    ret = ret.assign(date=ret["date"].astype("datetime64[ns]"), ticker=ret["ticker"].astype(str))
    out = []
    for lag, panel in DATA.panels.items():
        p = panel.merge(ret, on=["date", "ticker"], how="left")
        for h, col in zip(HORIZONS, cols):
            ds = double_sort(p, return_col=col)
            g = ds.groupby(["upside_quintile", "qio_tercile"], observed=True)["ret"].mean()
            out += [(lag, h, int(u), str(q), v) for (u, q), v in g.items()]
    pd.DataFrame(out, columns=["lag", "horizon", "upside_q", "qio_t", "mean_return"]).to_csv(
        OUT / "cell_means.csv", index=False)


def main() -> None:
    init()
    cell_means()
    seeds = np.random.SeedSequence(42).spawn(N)
    jobs = [(lag, i, s) for lag in DATA.panels for i, s in enumerate(seeds)]
    with Pool(8, initializer=init) as pool:
        rows = [r for chunk in pool.map(one, jobs, chunksize=5) for r in chunk]
    cols = ["lag", "permutation", "method", "horizon", "alpha_bps"]
    perm = pd.DataFrame(rows, columns=cols)
    perm.to_csv(OUT / "placebo_permutations.csv", index=False)
    summary = []
    for lag, panel in DATA.panels.items():
        for (m, h), obs in alphas(panel).items():
            x = perm[(perm.lag == lag) & (perm.method == m) & (perm.horizon == h)].alpha_bps
            summary.append((lag, m, h, round(obs, 1), len(x), round(x.mean(), 1),
                            round(x.std(), 1), round(x.quantile(0.95), 1),
                            round(float((x >= obs).mean()), 3)))
    out = pd.DataFrame(summary, columns=[
        "lag", "method", "horizon", "observed_bps", "n_perm", "placebo_mean",
        "placebo_sd", "placebo_p95", "p_one_sided"])
    out.to_csv(OUT / "placebo_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
