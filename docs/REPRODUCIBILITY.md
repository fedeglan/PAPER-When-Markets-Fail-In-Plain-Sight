# Reproducibility map

This document maps every table, figure, and numerical claim in
[`paper/when_markets_fail_ssrn_draft.pdf`](paper/when_markets_fail_ssrn_draft.pdf)
to the script that produces it.

Status legend:

- ✅ **Reproducible** — generator script exists and runs end-to-end.
- ⚠️ **Frozen artefact** — the file in the repo is the canonical
  artefact, but the producing script was not retained in v1.0 and
  cannot be re-run. Will be rebuilt in v1.1.
- 🔵 **Orphan** — produced by a script in this repo but not cited in
  the current SSRN draft (legacy from earlier revisions).

---

## 1. The end-to-end pipeline

A single command runs the entire reproducible pipeline:

```bash
bash scripts/run_pipeline.sh
```

This is equivalent to running, in order:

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
| 06 | `notebooks/06_figure_heatmap.py` | `analysis_panel.parquet` | `data/outputs/figures/figure1_four_quadrants.png` 🔵 | ~5 s |
| 07 | `notebooks/07_event_study.py` | `analysis_panel.parquet` | `mispricing_events.parquet`, `data/outputs/tables/table3_top_events.csv`, `data/outputs/figures/figure2_motivating_examples.png` 🔵 | ~5 s |
| 08 | `notebooks/08_robustness.py` | `analysis_panel.parquet` | `data/outputs/tables/table4_robustness.csv` | ~60 s |
| 08b | `notebooks/08b_robustness_reclassify.py` | `table4_robustness.csv` | rewrites `table4_robustness.csv` with `verdict` column | <1 s |
| 09 | `notebooks/09_master_summary.py` | several `data/processed/` parquets | `data/outputs/master_results_summary.txt` | ~30 s |

---

## 3. Paper artefact map

### Tables

| Paper artefact (`paper/tables/…`) | Status | Generator | Output file |
|---|---|---|---|
| `table1_four_quadrants.tex` | ✅ | `notebooks/04_main_analysis.py` | `data/outputs/tables/table1_four_quadrants.csv` |
| `table2_alpha_by_horizon.tex` | ✅ | `notebooks/05_alpha_by_horizon.py` | `data/outputs/tables/table2_alpha_by_horizon.csv` |
| `table3_event_study.tex` | ✅ | `notebooks/07_event_study.py` | `data/outputs/tables/table3_top_events.csv` |
| `table3a_panel_regression.tex` | ⚠️ | not retained — see Gap G-2 | `data/outputs/tables/table3a_panel_regression.csv` (frozen) |
| `table4_robustness.tex` | ✅ | `notebooks/08_robustness.py` + `08b_robustness_reclassify.py` | `data/outputs/tables/table4_robustness.csv` |
| `table_jackknife.tex` | ⚠️ | not retained — see Gap G-2 | (no CSV; frozen `.tex` only — see [`docs/notes/jackknife_note.md`](docs/notes/jackknife_note.md)) |
| `tableA1_nw_sensitivity.tex` | ⚠️ | not retained — see Gap G-2 | `data/outputs/tables/appendix_a1_nw_sensitivity.csv` (frozen) |
| `table3b_short_side.tex` | 🔵 | not cited in current draft | — |

### Figures

| Paper artefact | Status | Generator | Output file |
|---|---|---|---|
| `paper/figures/figure3_rolling_alpha_vs_qio.png` (TeX line 626) | ⚠️ | not retained — see Gap G-2 | frozen PNG; CSV at `data/outputs/tables/rolling_alpha_vs_qio.csv` |
| `data/outputs/figures/figure1_four_quadrants.png` | 🔵 | `notebooks/06_figure_heatmap.py` | not cited in current draft |
| `data/outputs/figures/figure2_motivating_examples.png` | 🔵 | `notebooks/07_event_study.py:121` | not cited in current draft |

### Headline numerical claims

These numbers appear in the abstract or main text. Each can be
verified from the listed output file.

| Claim | Value | Source |
|---|---|---|
| Sample size | 21,846 ticker-quarters | `data/processed/analysis_panel.parquet` (`len(df)`) |
| Sample period | 2010-01-13 to 2024-12-31 | `analysis_panel.parquet` (`date.min/max`) |
| 6-month alpha (top-decile upside × high QIO) | 949 bps/year (*t* = 3.40) | `table2_alpha_by_horizon.csv`, row `6m` |
| Upside-only alpha | 306 bps (*t* = 0.76) | `master_results_summary.txt` |
| QIO-only alpha | 77 bps (*t* = 0.40) | `master_results_summary.txt` |
| Post-2017 alpha | 1,090 bps (*t* = 2.72) | `table4_robustness.csv` (RC: split-period subsample) |
| Pre-2017 alpha | −319 bps | `table4_robustness.csv` (RC: split-period subsample) |
| Placebo *p*-value | 0.032 (500 iterations) | `data/outputs/tables/rc8_placebo_500.csv` |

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
by the non-QI institutional float. A reference implementation will be
added in v1.1 as `notebooks/00_qio_panel_build.py`.

### Gap G-2 — Downstream: four paper-cited artefacts without generators

Four artefacts cited in the current paper TeX have no producing script
in the repository: `figure3_rolling_alpha_vs_qio.png`,
`table3a_panel_regression.tex`, `table_jackknife.tex`, and
`tableA1_nw_sensitivity.tex`. They were produced by ad-hoc scripts
during the R1/R2/R3 revision rounds and were not folded back into
`notebooks/`.

**Status:** the artefact files (PNG, `.tex`, supporting CSVs where
present) are tracked in the repository as built. The exact numerical
values they display are correct. The shortcoming is that they cannot
be re-derived from `analysis_panel.parquet` by re-running a script.

**Replication path:** v1.1 will add four new scripts under
`notebooks/`:

- `notebooks/10_panel_regression.py` → `table3a_panel_regression.{csv,tex}`
- `notebooks/11_jackknife.py` → `table_jackknife.tex`
- `notebooks/12_nw_sensitivity.py` → `tableA1_nw_sensitivity.tex`
- `notebooks/13_rolling_alpha.py` → `figure3_rolling_alpha_vs_qio.png`

### Gap G-3 — `mispricing_events_clean.parquet`

`data/processed/mispricing_events_clean.parquet` (1,827 rows) exists
but is not produced by any script. `notebooks/07_event_study.py`
writes the un-cleaned variant (`mispricing_events.parquet`, 1,918
rows). The cleaning step (which dropped 91 rows, presumably duplicate
or low-coverage events) was performed interactively. No paper artefact
appears to depend on the `_clean` variant — `notebooks/09_master_summary.py`
reads it but its output is informational.

**Status:** non-blocking for the headline results.

---

## 5. Pipeline-time verification

After running the full pipeline, the following invariants should hold.
A small smoke test in `tests/` will check these in v1.0 (Phase 4):

```python
import pandas as pd
panel = pd.read_parquet("data/processed/analysis_panel.parquet")
assert len(panel) == 21846, f"expected 21,846 rows, got {len(panel):,}"
assert panel["date"].min().year == 2010
assert panel["date"].max().year == 2024

t2 = pd.read_csv("data/outputs/tables/table2_alpha_by_horizon.csv")
six_month = t2.loc[t2["horizon"] == "6m"]
assert abs(six_month["alpha_bps"].iloc[0] - 949) < 5      # ±5 bps tolerance
assert six_month["t_stat"].iloc[0] > 3.0                  # |t| > 3
```
