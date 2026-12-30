# When Markets Fail in Plain Sight

**Analyst Consensus, Institutional Constraints, and Predictable Mispricings in the S&P 500**

Glancszpigel, Federico M., When Markets Fail in Plain Sight: Analyst Consensus, Institutional Constraints, and Predictable Mispricings in the S&P 500 (May 29, 2026). Available at SSRN: https://ssrn.com/abstract=6977158 or http://dx.doi.org/10.2139/ssrn.6977158

---

## Abstract

Do analyst price targets predict returns more when a stock's institutional
ownership is dominated by quasi-indexers? We study 21,846 S&P 500 ticker-date
observations from 2010 to 2024. Stocks are sorted on each signal date into
quintiles of consensus upside, ranked against the firm's own history, and into
terciles of quasi-indexer ownership (QIO), using ownership data from August 15
of each year. A portfolio long high-QIO and short low-QIO stocks within the top
upside quintile, held in overlapping six-month cohorts, earns a Fama–French
five-factor plus momentum alpha of **8.5% per year** (*t* = 2.47; placebo
*p* = 0.030). At twelve months the alpha is 3.6% (*t* = 1.20). Neither sort on
its own is significant at six months. The result is fragile. It relies on
sorting at individual signal dates, where each leg holds a median of three
stocks, and it disappears when signals are pooled by calendar quarter (1.5%,
*t* = 0.86). Price data are missing for most firms that left the index, so
survivorship bias cannot be ruled out. The six-month horizon was not
pre-registered.

> **Note on this version (December 2026).** Earlier versions regressed forward
> returns on factors dated in the signal month, which precedes the holding
> period, so the reported alphas were not factor-adjusted. This version corrects
> that error and several others, and the main results changed. Appendix C of the
> paper lists the changes. Outputs of the earlier version are in
> [`data/outputs/superseded/`](data/outputs/superseded/).

**Keywords:** limits to arbitrage; analyst price targets; institutional
ownership; benchmark constraints; quasi-indexers; market
efficiency.

**JEL:** G11 · G12 · G14 · G23.

---

## Repository purpose

This repository contains the full implementation, data pipeline, and
figure/table-generation code for the paper. It is published so that
readers can:

1. Verify the construction of every variable used in the paper.
2. Check every number in the paper against the aggregates in
   `data/outputs/revision/`.
3. Re-run the pipeline from raw data, given an independent subscription
   to the proprietary inputs and a rebuilt ownership panel (see [DATA.md](docs/DATA.md)).

---

## Quick start

```bash
# 1. Clone and create a Python 3.14 environment
git clone https://github.com/fedeglan/PAPER-When-Markets-Fail-In-Plain-Sight.git
cd PAPER-When-Markets-Fail-In-Plain-Sight
python3.14 -m venv .venv
source .venv/bin/activate

# 2. Install (pinned versions)
pip install -e .

# 3. Verify the install
python -c "import config; from src.analysis.double_sort import double_sort; print('OK')"
```

The results in this version were computed with Python 3.9.18, pandas 2.2.3,
numpy 1.26.4 and statsmodels 0.14.0. They have not been re-run under the pinned
Python 3.14 environment.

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
file → expected runtime) is in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

**Expected runtime on a 2024 MacBook Pro (M3, 16 GB RAM):**
- Stage 03 (`yfinance` price download, first run): ~10 minutes
- Stage 03 (cached re-run): ~30 seconds
- Stages 04 through 09 combined: ~3 minutes
- Stage 12 (500-draw placebo) is the slowest of the remaining stages

**No GPU required.** No multi-core parallelism is exploited; the
pipeline runs single-threaded.

---

## Data

The paper uses five data sources. Three are public and free; two are
proprietary (LSEG / Refinitiv) and require an independent subscription.

| Source | Access | Notes |
|---|---|---|
| Kenneth French Data Library (FF5, Mom, 25 ME×OP) | Free, auto-downloaded by `src/data/french_loader.py` | Public reference factors. |
| S&P 500 constituent history (`fja05680/sp500`) | Free GitHub repo, auto-downloaded by `src/data/sp500_universe.py` | Point-in-time membership. |
| Yahoo Finance adjusted prices | Free, downloaded by `notebooks/03_forward_returns.py` | Incomplete for firms that left the index (237 of 326 have no prices). |
| LSEG / Refinitiv I/B/E/S analyst price targets | **Paid LSEG Workspace subscription required** | See [DATA.md §2.1](docs/DATA.md) for exact field codes. |
| LSEG / Refinitiv institutional holdings (Investor Type) | **Paid LSEG Workspace subscription required** | The `Investor Turnover code` field is load-bearing for the QIO computation. See [DATA.md §2.2](docs/DATA.md). |

Because of the proprietary inputs, this repository **cannot bundle the
raw data**. A replicator with their own LSEG access can reconstruct the
raw inputs by following the recipe in [DATA.md](docs/DATA.md).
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
│   │   ├── double_sort.py     ← double sort + cumulative-window alpha (control)
│   │   ├── calendar_time.py   ← calendar-time cohorts and alpha (primary)
│   │   └── revision_specs.py  ← portfolio definitions used by 10–13
│   └── data/
│       ├── sp500_universe.py  ← public-data downloader (S&P 500 history)
│       └── french_loader.py   ← public-data downloader (Kenneth French)
│
├── notebooks/                 ← numbered .py scripts forming the pipeline
│   ├── 01_signal_construction.py    ← signal panel from LSEG price targets
│   ├── 02_qio_merge.py              ← point-in-time merge with QIO ownership
│   ├── 03_forward_returns.py        ← yfinance prices + forward returns
│   ├── 04_main_analysis.py          ← 12m control, June 30 ownership
│   ├── 05_alpha_by_horizon.py       ← control by horizon, June 30 ownership
│   ├── 06_figure_heatmap.py         ← heatmap (not in the paper)
│   ├── 07_event_study.py            ← event list, June 30 ownership
│   ├── 08_robustness.py             ← RC1–RC10 on the control
│   ├── 08b_robustness_reclassify.py ← labels the RC table
│   ├── 09_master_summary.py         ← text summary (runs last)
│   ├── 10_revision_alphas.py        ← every alpha in the paper
│   ├── 11_revision_checks.py        ← data checks, events, panel regression
│   ├── 12_revision_placebo.py       ← 500-draw placebo
│   └── 13_paper_tables.py           ← all paper tables and Figure 3
│
├── scripts/
│   └── run_pipeline.sh        ← end-to-end driver
│
├── data/
│   ├── raw/                   ← gitignored; you supply (see DATA.md)
│   ├── processed/             ← gitignored; intermediate parquets
│   └── outputs/               ← tracked
│       ├── revision/          ← results reported in the paper
│       ├── tables/, figures/  ← outputs of 04–08 (control)
│       └── superseded/        ← first-version outputs; do not cite
│
├── docs/                      ← DATA.md, REPRODUCIBILITY.md
│
└── paper/
    ├── when_markets_fail_ssrn_draft.{tex,pdf}    ← current paper
    ├── references.bib
    ├── tables/                ← LaTeX-format tables \input by the paper
    └── figures/               ← figure3 PNG \includegraphics by the paper
```

---

## Known reproducibility gaps

1. The script that builds
   `data/processed/ownership_panel_lseg_final.parquet` from raw LSEG
   holdings was not retained. The panel is not in this repository because
   of LSEG redistribution terms. **This affects every result**, since all
   of them use QIO.
2. Prices come from Yahoo Finance and are missing for most firms that left
   the index, so a rerun can differ and survivorship bias remains.

Every table and figure in the paper has a generating script. See
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

---

## Citation
If you cite the **code** specifically, please use the metadata in
[`CITATION.cff`](CITATION.cff) (added in v1.0).

---

## Development

For replicators who want to run the test suite or linter locally:

```bash
pip install -e ".[dev]"

# Tests (47; those that need data/processed/ or data/raw/ auto-skip
# when the files are absent)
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
Data is **not** covered by the code license — see [DATA.md](docs/DATA.md)
for source-specific terms.
