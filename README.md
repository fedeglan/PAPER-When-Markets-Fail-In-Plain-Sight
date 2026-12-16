# When Markets Fail in Plain Sight

**Analyst Consensus, Institutional Constraints, and Predictable Mispricings in the S&P 500**

Glancszpigel, Federico M., When Markets Fail in Plain Sight: Analyst Consensus, Institutional Constraints, and Predictable Mispricings in the S&P 500 (May 29, 2026). Available at SSRN: https://ssrn.com/abstract=6977158 or http://dx.doi.org/10.2139/ssrn.6977158

---

## Abstract

In October 2022, Meta Platforms traded at $93 per share while the
consensus analyst price target stood at $155 — a 67% implied upside
disseminated daily in public research. Quasi-indexer institutions held
approximately 76% of the float. The price declined for another six
weeks before more than doubling over the subsequent twelve months. We
document that this episode represents a systematic pattern. Using
21,846 S&P 500 ticker-quarters from 2010 to 2024, we show that the
joint condition of unusually high analyst consensus upside (top decile
of a firm's own history) and high quasi-indexer ownership predicts
6-month forward returns with a factor-adjusted alpha of **949 basis
points per year** (*t* = 3.40; non-parametric placebo *p* = 0.032 at
500 iterations). Neither variable alone predicts returns. The effect
is concentrated in the post-2017 regime (α = 1,090 bps, *t* = 2.72),
absent in 2010–2016 (α = −319 bps), and the regime break coincides
with aggregate quasi-indexer ownership crossing approximately 75% of
S&P 500 institutional holdings — the threshold above which constrained
capital becomes the dominant marginal price-setter. The S&P 500 appears
informationally efficient — professional analysts correctly identify
cross-sectional discounts in real time — but structurally inefficient:
the capital that observes these discounts is bound by benchmark
mandates that prohibit exploiting them.

**Keywords:** limits to arbitrage; analyst price targets; institutional
ownership; benchmark constraints; quasi-indexers; passive investing;
market efficiency.

**JEL:** G11 · G12 · G14 · G23.

---

## Repository purpose

This repository contains the full implementation, data pipeline, and
figure/table-generation code for the paper. It is published so that
readers can:

1. Verify the construction of every variable used in the paper.
2. Re-run the analysis against the supplied processed data and
   reproduce every table and figure cited in the paper.
3. Re-run the full pipeline from raw data, given an independent
   subscription to the proprietary inputs (see [DATA.md](DATA.md)).

---

## Quick start

```bash
# 1. Clone and create a Python 3.14 environment
git clone <<TODO: repo URL>>
cd when-markets-fail-in-plain-sight
python3.14 -m venv .venv
source .venv/bin/activate

# 2. Install (pinned to the environment that produced the paper)
pip install -e .

# 3. Verify the install
python -c "import config; from src.analysis.double_sort import double_sort; print('OK')"
```

For byte-exact environment reproduction (full transitive dependency
freeze, 138 packages):

```bash
pip install -r requirements-lock.txt
```

---

## Reproducing the paper

The pipeline is a sequence of small Python scripts under
[`notebooks/`](notebooks/). Each script reads from `data/processed/`
(or `data/raw/`) and writes to `data/processed/` or `data/outputs/`.

```bash
# Run the full pipeline end-to-end (assumes raw data already in data/raw/)
bash scripts/run_pipeline.sh
```

A complete artefact-by-artefact map (paper table → script → output
file → expected runtime) is in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

**Expected runtime on a 2024 MacBook Pro (M3, 16 GB RAM):**
- Stage 03 (`yfinance` price download, first run): ~10 minutes
- Stage 03 (cached re-run): ~30 seconds
- Stages 04 through 09 combined: ~3 minutes

**No GPU required.** No multi-core parallelism is exploited; the
pipeline runs single-threaded.

---

## Data

The paper uses four data sources. Two are public and free; two are
proprietary (LSEG / Refinitiv) and require an independent subscription.

| Source | Access | Notes |
|---|---|---|
| Kenneth French Data Library (FF5, Mom, 25 ME×OP) | Free, auto-downloaded by `src/data/french_loader.py` | Public reference factors. |
| S&P 500 constituent history (`fja05680/sp500`) | Free GitHub repo, auto-downloaded by `src/data/sp500_universe.py` | Survivorship-bias-free. |
| LSEG / Refinitiv I/B/E/S analyst price targets | **Paid LSEG Workspace subscription required** | See [DATA.md §2.1](DATA.md) for exact field codes. |
| LSEG / Refinitiv institutional holdings (Investor Type) | **Paid LSEG Workspace subscription required** | The `Investor Turnover code` field is load-bearing for the QIO computation. See [DATA.md §2.2](DATA.md). |

Because of the proprietary inputs, this repository **cannot bundle the
raw data**. A replicator with their own LSEG access can reconstruct the
raw inputs bit-for-bit by following the recipe in [DATA.md](DATA.md).
The processed analysis panel that drives downstream stages 04–09
(`data/processed/analysis_panel.parquet`, ~2.9 MB) is also gitignored
out of caution; please contact the author if you need it for academic
review.

---

## Repository layout

```
.
├── README.md                  ← this file
├── LICENSE                    ← MIT (code only — see DATA.md for data terms)
├── pyproject.toml             ← project metadata, Python ≥ 3.14, pinned deps
├── requirements.txt           ← pinned direct dependencies
├── config.py                  ← paths, sample window, signal thresholds
│
├── src/                       ← reusable analysis modules
│   ├── analysis/
│   │   ├── signal_builder.py  ← signal panel construction (used by notebook 01)
│   │   └── double_sort.py     ← double-sort + FF5+MOM alpha (used by 04/05/06/08/09)
│   └── data/
│       ├── sp500_universe.py  ← public-data downloader (S&P 500 history)
│       └── french_loader.py   ← public-data downloader (Kenneth French)
│
├── notebooks/                 ← numbered .py scripts forming the pipeline
│   ├── 01_signal_construction.py    ← signal panel from LSEG price targets
│   ├── 02_qio_merge.py              ← point-in-time merge with QIO ownership
│   ├── 03_forward_returns.py        ← yfinance prices + forward returns
│   ├── 04_main_analysis.py          ← Table 1, Table 2 (4-quadrant + alpha)
│   ├── 05_alpha_by_horizon.py       ← Table 2 by horizon
│   ├── 06_figure_heatmap.py         ← Figure 1 (orphan; not in current draft)
│   ├── 07_event_study.py            ← Table 3 + Figure 2 (Figure 2 orphan)
│   ├── 08_robustness.py             ← Table 4 (RC1–RC10)
│   ├── 08b_robustness_reclassify.py ← re-scores Table 4 with new verdict
│   └── 09_master_summary.py         ← consolidates results to text report
│
├── scripts/
│   └── run_pipeline.sh        ← end-to-end driver
│
├── data/
│   ├── raw/                   ← gitignored; you supply (see DATA.md)
│   ├── processed/             ← gitignored; intermediate parquets
│   └── outputs/               ← tracked; CSV tables, PNG figures, master summary
│
├── docs/
│
└── paper/
    ├── when_markets_fail_ssrn_draft.{tex,pdf}    ← current paper
    ├── references.bib
    ├── tables/                ← LaTeX-format tables \input by the paper
    ├── figures/               ← figure3 PNG \includegraphics by the paper
    └── archive/               ← superseded drafts (R1, R2, R3, etc.)
```

---

## Known reproducibility gaps

This repository is **mostly but not fully self-replicating** as of v1.0.
The known gaps are documented openly here so that future users
understand what needs to be reconstructed. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the per-artefact status.

1. The script that produces
   `data/processed/ownership_panel_lseg_final.parquet` from raw LSEG
   holdings was not retained in version control; the panel itself is
   shipped (subject to the LSEG redistribution restriction).
2. The producing scripts for figure 3, table 3a, the jackknife table,
   and appendix table A1 were generated in interactive sessions during
   the R1/R2/R3 revision rounds and were not retained. The artefact
   files (PDFs, PNGs, CSVs, `.tex`) are in the repo as built; the code
   to regenerate them is being reconstructed and will appear in a v1.1
   release.

These gaps do not affect the headline result (Table 2, Table 4, Figure 1),
which can be regenerated from `analysis_panel.parquet` end-to-end.

---

## Citation
If you cite the **code** specifically, please use the metadata in
[`CITATION.cff`](CITATION.cff) (added in v1.0).

---

## Development

For replicators who want to run the test suite or linter locally:

```bash
pip install -e ".[dev]"

# Tests (29 fast smoke tests; pipeline-invariant tests auto-skip
# when data/processed/analysis_panel.parquet is absent)
pytest -v

# Linter (configured in pyproject.toml)
ruff check .

# Code formatter — opt-in only, NOT applied automatically.
# Preview changes first:
black --check --diff .
```

---

## License

Code is released under the **MIT License** ([LICENSE](LICENSE)).
Data is **not** covered by the code license — see [DATA.md](DATA.md)
for source-specific terms.
