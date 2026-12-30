# Reproducibility map

This document maps every table, figure, and numerical claim in
[`paper/when_markets_fail_ssrn_draft.pdf`](../paper/when_markets_fail_ssrn_draft.pdf)
to the script that produces it.

All results in the paper come from notebooks 10–13. They use ownership from
15 August and measure alpha against holding-period factors. Notebooks 04–08
produce a control with ownership from 30 June; their outputs are not in the paper.

---

## 1. The end-to-end pipeline

A single command runs the entire reproducible pipeline:

```bash
bash scripts/run_pipeline.sh
```

This is equivalent to running, in order (with `PYTHONPATH=.`):

```bash
python notebooks/01_signal_construction.py
python notebooks/02_qio_merge.py
python notebooks/03_forward_returns.py
python notebooks/04_main_analysis.py
python notebooks/05_alpha_by_horizon.py
python notebooks/06_figure_heatmap.py
python notebooks/07_event_study.py
python notebooks/08_robustness.py
python notebooks/08b_robustness_reclassify.py
python notebooks/10_revision_alphas.py
python notebooks/11_revision_checks.py
python notebooks/12_revision_placebo.py
python notebooks/13_paper_tables.py
python notebooks/09_master_summary.py
```

**Prerequisites:**

- `data/raw/lseg_price_targets/price_targets_panel.parquet` — supplied
  by replicator (see [DATA.md §2.1](DATA.md)).
- `data/raw/lseg_ownership/holdings_{2010..2024}.parquet` — supplied
  by replicator (see [DATA.md §2.2](DATA.md)).
- `data/raw/sp500_constituents/sp500_history.csv` — auto-downloadable
  via `src.data.sp500_universe.SP500Universe.download()`.
- `data/raw/french/{ff5,mom,size_op}.parquet` — auto-downloadable
  via `src.data.french_loader.download_french_factors()`.
- `data/processed/ownership_panel_lseg_final.parquet` — supplied by
  author (the producing script was not retained; see Gap G-1 below).

---

## 2. Pipeline stages and intermediate outputs

| Stage | Script | Reads | Writes | Runtime |
|---|---|---|---|---|
| 01 | `notebooks/01_signal_construction.py` | `data/raw/lseg_price_targets/price_targets_panel.parquet`, `data/raw/sp500_constituents/sp500_history.csv` | `data/processed/signal_panel.parquet` (21,846 × 10) | ~10 s |
| 02 | `notebooks/02_qio_merge.py` | `signal_panel.parquet`, `ownership_panel_lseg_final.parquet` | `signal_qio_panel.parquet` (21,846 × 15) | ~5 s |
| 03 | `notebooks/03_forward_returns.py` | `signal_qio_panel.parquet`; `yfinance` (network) | `price_history.parquet`, `sp500_prices.parquet`, `analysis_panel.parquet` (21,846 × 27) | ~10 min first run; ~30 s cached |
| 04 | `notebooks/04_main_analysis.py` | `analysis_panel.parquet` | `data/outputs/tables/table1_four_quadrants.csv`, `table2_alpha.csv` | ~30 s |
| 05 | `notebooks/05_alpha_by_horizon.py` | `analysis_panel.parquet` | `data/outputs/tables/table2_alpha_by_horizon.csv` | ~30 s |
| 06 | `notebooks/06_figure_heatmap.py` | `analysis_panel.parquet` | `data/outputs/figures/figure1_four_quadrants.png` | ~5 s |
| 07 | `notebooks/07_event_study.py` | `analysis_panel.parquet` | `mispricing_events.parquet`, `data/outputs/tables/table3_top_events.csv`, `data/outputs/figures/figure2_motivating_examples.png` | ~5 s |
| 08 | `notebooks/08_robustness.py` | `analysis_panel.parquet` | `data/outputs/tables/table4_robustness.csv` | ~60 s |
| 08b | `notebooks/08b_robustness_reclassify.py` | `table4_robustness.csv` | rewrites `table4_robustness.csv` with `verdict` column | <1 s |
| 10 | `notebooks/10_revision_alphas.py` | `signal_panel.parquet`, `price_history.parquet`, `ownership_panel_lseg_final.parquet`, French factors | `data/outputs/revision/alphas.csv` |  |
| 11 | `notebooks/11_revision_checks.py` | as stage 10, plus constituent history | other CSVs in `data/outputs/revision/` |  |
| 12 | `notebooks/12_revision_placebo.py` | as stage 10 | `placebo_permutations.csv`, `placebo_summary.csv` |  |
| 13 | `notebooks/13_paper_tables.py` | `data/outputs/revision/` and the stage 10 inputs | `paper/tables/*.tex`, `paper/figures/figure3_rolling_alpha_vs_qio.png`, `calendar_turnover.csv`, `dedup_check.csv` |  |
| 09 | `notebooks/09_master_summary.py` | `data/outputs/revision/` | `data/outputs/master_results_summary.txt` | <1 s |

---

## 3. Paper artefact map

`notebooks/13_paper_tables.py` writes every artefact below. Sources are in
`data/outputs/revision/`.

| Paper artefact | Source |
|---|---|
| Table 1, `table1_four_quadrants.tex` | `cell_means.csv` |
| Table 2, `table2_alpha_by_horizon.tex` | `alphas.csv` |
| Table 3, `table3_event_study.tex` | `events_and_turnover.csv` and the panel |
| Table 4, `table3a_panel_regression.tex` | `panel_regression.csv` |
| Table 5, `table4_robustness.tex` | `alphas.csv`, `calendar_turnover.csv`, `dedup_check.csv` |
| Table 6, `table_jackknife.tex` | `alphas.csv` |
| Appendix A, `tableA1_nw_sensitivity.tex` | `alphas.csv` |
| Figure 1, `figure3_rolling_alpha_vs_qio.png` | `alphas.csv` and the panel |

### Headline numbers

Calendar-time alpha, basis points per year, ownership from 15 August.

| Claim | Value | Source |
|---|---|---|
| Sample size | 21,846 ticker-date observations | `analysis_panel.parquet` |
| Sample period | 2010-01-13 to 2024-12-31 | `analysis_panel.parquet` |
| 6-month alpha (primary) | 847 (*t* = 2.47) | `alphas.csv`, `main` |
| 12-month alpha | 364 (*t* = 1.20) | `alphas.csv`, `main` |
| 6-month alpha, 2010–2016 signals | 1,094 (*t* = 2.09) | `alphas.csv`, `sub_2010_2016` |
| 6-month alpha, 2017–2024 signals | 935 (*t* = 2.20) | `alphas.csv`, `sub_2017_2024` |
| 6-month alpha, quarterly sort | 153 (*t* = 0.86) | `alphas.csv`, `quarterly_sort` |
| 6-month alpha, upside sort only | 24 (*t* = 0.11) | `alphas.csv`, `single_upside_q5_q1` |
| 6-month alpha, QIO sort only | 136 (*t* = 0.79) | `alphas.csv`, `single_qio_high_low` |
| Placebo *p*, 6 / 12 months | 0.030 / 0.130 | `placebo_summary.csv` |

---

## 4. Known reproducibility gaps

### Gap G-1 — Upstream: raw LSEG holdings → quarterly QIO panel

`data/processed/ownership_panel_lseg_final.parquet` is consumed by
`notebooks/02_qio_merge.py` but no script in `notebooks/` produces it.
The transformation from `data/raw/lseg_ownership/holdings_{year}.parquet`
to a quarterly ticker-level QIO/DIO/TIO panel was performed in an
interactive session and was not retained.

**Status:** the panel itself (6,344 rows, columns: `ticker`,
`formation_year`, `quarter_end`, `quasi_indexer_ownership`,
`dedicated_ownership`, `transient_ownership`, `total_inst_shares`,
`non_qi_institutional_pct`, `n_filers`, `year`) exists in
`data/processed/` and is used as-is by stage 02.

**Replication path:** a replicator with LSEG access can reconstruct
the panel by aggregating `data/raw/lseg_ownership/holdings_{year}.parquet`
on `(ticker, formation_year)`, classifying each filer's `Investor
Turnover code` as quasi-indexer / dedicated / transient (mapping table
in [DATA.md §2.2](DATA.md)), summing shares per class, and dividing
by total institutional shares.

### Gap G-2 — Closed

Figure 3, the panel regression, the jackknife and the Newey–West table had no
generating script in the first version. `notebooks/13_paper_tables.py` now
produces them.

### Gap G-3 — `mispricing_events_clean.parquet`

`data/processed/mispricing_events_clean.parquet` (1,827 rows) exists
but is not produced by any script. `notebooks/07_event_study.py`
writes the un-cleaned variant (`mispricing_events.parquet`, 1,918
rows). The cleaning step (which dropped 91 rows, presumably duplicate
or low-coverage events) was performed interactively. No paper
artefact depends on it.

**Status:** non-blocking for the headline results.

---

## 5. Pipeline-time verification

`tests/test_pipeline_invariants.py` checks the panel shape and the headline
alpha, and `tests/test_market_alpha.py` checks that the market's own excess
return has zero alpha under both estimators. Tests that need the data skip when
it is absent.

```bash
pytest -q
```
