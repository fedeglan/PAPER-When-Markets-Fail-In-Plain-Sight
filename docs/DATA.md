# Data sources

This document describes every dataset used in the paper:
**source**, **vintage / snapshot date**, **license / terms of use**,
**preprocessing applied**, and **redistribution restrictions**. A
replicator with the right access should be able to reconstruct each
input bit-for-bit by following the recipes below.

The on-disk layout is:

```
data/
├── raw/
│   ├── lseg_price_targets/
│   │   └── price_targets_panel.parquet           ← LSEG (proprietary)
│   ├── lseg_ownership/
│   │   └── holdings_{2010..2024}.parquet         ← LSEG (proprietary)
│   ├── sp500_constituents/
│   │   └── sp500_history.csv                     ← public (auto-download)
│   └── french/
│       ├── ff5.parquet
│       ├── mom.parquet
│       └── size_op.parquet                       ← public (auto-download)
└── processed/
    └── ownership_panel_lseg_final.parquet        ← derived from lseg_ownership/
```

`data/raw/` and `data/processed/` are gitignored. The repository ships
no raw data and no processed data.

---

## 1. Public sources (auto-downloadable)

### 1.1 Kenneth French Data Library

| Field | Value |
|---|---|
| **Source** | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html |
| **Files used** | `F-F_Research_Data_5_Factors_2x3_CSV.zip`, `F-F_Momentum_Factor_CSV.zip`, `25_Portfolios_ME_OP_5x5_CSV.zip` |
| **Vintage** | The file Dartmouth serves at request time. The paper used the snapshot retrieved 2026-04-16. |
| **License** | "Available for individual academic and research use." Redistribution requires permission. |
| **Restrictions** | Do not bundle the parquet files in a public repository. |
| **Auto-download** | `python -c "from src.data.french_loader import download_french_factors; download_french_factors()"` |

**Preprocessing.** `src/data/french_loader.py` parses the YYYYMM-keyed
monthly section of each CSV, converts from percentage to decimal
returns (divides by 100), and writes a parquet file per factor under
`data/raw/french/`. No filtering or reweighting. The QMJ proxy used
in robustness checks (`build_qmj_proxy_from_french`) is constructed
as `BIG HiOP − BIG LoOP` from the 25 ME × OP value-weighted portfolios.

### 1.2 S&P 500 constituent history

| Field | Value |
|---|---|
| **Source** | https://github.com/fja05680/sp500 |
| **File used** | `sp-500-historical-components-and-changes(MM-DD-YYYY).csv` (most recent dated CSV in the repo) |
| **Vintage** | The file's filename contains the snapshot date. Paper uses snapshot dated 2026-01-14 (5,499 KB; 2,705 daily snapshots). |
| **License** | MIT-equivalent (the `fja05680/sp500` repo declares no formal license; treated as public-domain compilation of public data). |
| **Auto-download** | `python -c "from src.data.sp500_universe import SP500Universe; SP500Universe().download(dest_path='data/raw/sp500_constituents/sp500_history.csv')"` |

**Preprocessing.** `src/data/sp500_universe.py` parses the CSV (each
row is a date and a comma-separated ticker list), derives
addition/deletion events from consecutive snapshot diffs, and provides
point-in-time membership lookups. Only the parsed CSV is read by the
pipeline; `notebooks/01_signal_construction.py` uses the
`is_sp500_member_vec` helper to apply point-in-time S&P 500 membership
to each `(ticker, date)` row of the price-target panel.

### 1.3 yfinance (Yahoo Finance) adjusted prices

| Field | Value |
|---|---|
| **Source** | `yfinance==1.2.2` Python library |
| **Tickers** | The 813 tickers retrieved, covering the S&P 500 between 2010-01-01 and 2024-12-31 (derived from §1.2). |
| **Date range** | 2010-01-01 to 2025-06-30 (the extra 6 months supports the 24-month forward-return horizon). |
| **Frequency** | Daily, adjusted close. |
| **Vintage** | Captured during the first run of `notebooks/03_forward_returns.py`. Cached to `data/processed/price_history.parquet` (~14 MB) for re-runs. |
| **License** | Yahoo Finance Terms of Service permit personal and academic use; redistribution of bulk price data is restricted. The cache parquet is gitignored. |

**Preprocessing.** `notebooks/03_forward_returns.py` downloads
adjusted close prices via `yf.download(...)`, deduplicates and
forward-fills small gaps, computes forward returns at 3, 6, 12, and
24 trading-month horizons (63, 126, 252, 504 trading days), and writes
`analysis_panel.parquet`. Tickers with missing data at any required
horizon are kept; the `fwd_return_*m` column is `NaN` for those rows.

---

## 2. Proprietary sources (require LSEG / Refinitiv subscription)

The paper's two main inputs come from LSEG (formerly Refinitiv).
**These are not redistributable.** A replicator with LSEG Workspace or
Datastream access can reconstruct them as follows.

### 2.1 LSEG analyst price targets (I/B/E/S consensus)

| Field | Value |
|---|---|
| **Source** | LSEG Workspace → Datastream API (or equivalent: Refinitiv Eikon, WRDS I/B/E/S "Detail" / "Summary" tables) |
| **File on disk** | `data/raw/lseg_price_targets/price_targets_panel.parquet` (1.1 MB) |
| **Schema** | 8 columns, 34,897 rows |
| **Date range** | 2009-12-21 to 2024-12-31, quarterly (calendar quarter-ends) |
| **License** | LSEG Workspace subscription terms. **No redistribution permitted.** |

**Schema:**

| Column | Type | Description |
|---|---|---|
| `ric` | str | Reuters Instrument Code (e.g. `AAPL.OQ`) |
| `ticker` | str | Trading ticker derived from `ric` |
| `date` | datetime | Quarter-end snapshot date |
| `pt_mean` | float | Mean of analyst 12-month-ahead price targets |
| `pt_median` | float | Median of analyst 12-month-ahead price targets |
| `pt_std` | float | Standard deviation across analysts |
| `price_close` | float | Stock close price on `date` |
| `upside_raw` | float | `(pt_mean / price_close) - 1` (point-in-time) |

**Replication recipe (LSEG Workspace):**

1. Universe: all firms ever in the S&P 500 between 2010-01-01 and
   2024-12-31 (813 tickers; obtain RICs via Datastream's static
   constituent history or via §1.2 + a manual RIC-to-ticker map).
2. Pull the I/B/E/S consensus table for each RIC at each calendar
   quarter-end:
   - mean of 12-month-ahead price targets (Datastream code:
     `MNTPRC#`),
   - median (`MNTPRCM#`),
   - standard deviation across reporting analysts (`STDTPRC#`),
   - close price on the same date (`P#`).
3. Combine into one long DataFrame with the schema above. Compute
   `upside_raw = pt_mean / price_close − 1`.
4. Persist as parquet at `data/raw/lseg_price_targets/price_targets_panel.parquet`.

**Preprocessing applied by the pipeline (in `notebooks/01_signal_construction.py`):**

- Filter to point-in-time S&P 500 members on `date`.
- Drop rows with `pt_std.isna()` or `upside_raw.isna()`.
- Drop rows where `|upside_raw| >= 2.0` (caps extreme outliers).
- Drop rows where `price_close <= $5` (penny-stock filter).
- Compute the firm-relative percentile rank `upside_pct` as the
  expanding share of the firm's own prior history at or below the
  current `upside_raw` (minimum history: 8 quarters).

### 2.2 LSEG institutional holdings (Investor Type)

| Field | Value |
|---|---|
| **Source** | LSEG Workspace → Ownership module (or equivalent: Refinitiv Eikon Ownership, WRDS Thomson Reuters / Refinitiv Institutional Ownership) |
| **Files on disk** | `data/raw/lseg_ownership/holdings_{2010..2024}.parquet` (15 yearly files; ~93 MB total) |
| **Schema** | 10 columns; row counts 250k–700k per year |
| **Date range** | Quarter-end snapshots (formation date = June 30 of each year) |
| **License** | LSEG Workspace subscription terms. **No redistribution permitted.** |

**Schema (per yearly file):**

| Column | Type | Description |
|---|---|---|
| `Instrument` | str | RIC of the held security |
| `ticker` | str | Trading ticker |
| `Investor Full Name` | str | Filer name (e.g. "Vanguard Group Inc") |
| `Investor Shares Held` | int | Shares held by this filer |
| `Investor Type Description` | str | LSEG investor-type taxonomy (e.g. "Investment Adviser", "Pension Fund") |
| `Investor Turnover code` | str | **LOAD-BEARING.** LSEG turnover classification. Maps to Bushee QIX/DED/TRA. |
| `Investor Portfolio Number Of Securities Held` | int | Total securities in the filer's portfolio (used for diversification proxy) |
| `Holdings Filing Date` | datetime | When the holding was reported |
| `Holdings Filing Type` | str | E.g. "13F-HR" |
| `formation_year` | int | Year of the June-30 portfolio formation date this snapshot supports |

**Why the `Investor Turnover code` field matters.** This field is
LSEG's proxy for the Bushee (1998, 2001) institutional-investor
classification. The mapping used in this paper is:

| `Investor Turnover code` value | Class | Meaning |
|---|---|---|
| `Low` (Investor Portfolio Securities Held > 75) | **Quasi-Indexer (QIX)** | Highly diversified, low turnover — e.g. index funds |
| `Low` or `Moderate` (Investor Portfolio Securities Held ≤ 75) | **Dedicated (DED)** | Concentrated, low/moderate turnover — e.g. Berkshire-style |
| `High` | **Transient (TRA)** | High turnover — e.g. hedge funds |

The exact classification rule is implemented in the (gap G-1) script
that produces `data/processed/ownership_panel_lseg_final.parquet`.
That script was not retained.

**Replication recipe (LSEG Workspace):**

1. Universe: same 813 tickers as §2.1.
2. For each year `Y` in 2010–2024, pull the Ownership snapshot as of
   `Y-06-30` for each ticker. Required fields: investor full name,
   shares held, investor type description, **investor turnover code**,
   portfolio breadth, filing date, filing type.
3. Persist one parquet per year at
   `data/raw/lseg_ownership/holdings_{Y}.parquet` with the 10-column
   schema above.
4. Aggregate to quarterly ticker-level QIO using the mapping above
   and write `data/processed/ownership_panel_lseg_final.parquet`
   (schema documented in [REPRODUCIBILITY.md §4 Gap G-1](REPRODUCIBILITY.md)).

**Preprocessing applied by the pipeline (in `notebooks/02_qio_merge.py`):**

- Renames `quasi_indexer_ownership` → `qio`, `dedicated_ownership` →
  `dio`, `transient_ownership` → `tio`, `n_filers` → `n_qix_holders`.
- Point-in-time merges each `(ticker, signal_date)` to the most recent
  prior June-30 QIO snapshot using `pd.merge_asof(direction='backward')`.
  The paper does not use this merge: June 30 holdings are public only up
  to 45 days later, so `src/analysis/revision_specs.py` applies each
  reading from August 15.

---

## 3. Derived intermediate datasets (not raw, not outputs)

These live under `data/processed/` (gitignored) and are produced by
the pipeline. They are documented here because someone reviewing the
results may need to know what they are.

| File | Producer | Schema |
|---|---|---|
| `signal_panel.parquet` | `01_signal_construction.py` | 21,846 × 10 — adds `in_sp500`, `upside_pct` to the raw price-target panel |
| `signal_qio_panel.parquet` | `02_qio_merge.py` | 21,846 × 15 — adds 5 QIO columns via point-in-time merge |
| `analysis_panel.parquet` | `03_forward_returns.py` | 21,846 × 27 — adds 4 forward-return horizons + benchmark columns |
| `price_history.parquet` | `03_forward_returns.py` (cache) | 4,097 trading days × 549 tickers — yfinance adjusted close |
| `sp500_prices.parquet` | `03_forward_returns.py` (cache) | 4,097 days × 1 — SPY benchmark |
| `mispricing_events.parquet` | `07_event_study.py` | 1,918 × 27 — joint top-decile-upside × high-QIO events |
| `mispricing_events_clean.parquet` | not produced (Gap G-3) | 1,827 × 27 — interactively cleaned variant |
| `ownership_panel_lseg_final.parquet` | not produced (Gap G-1) | 6,344 × 10 — quarterly ticker-level QIO/DIO/TIO panel |

---

## 4. Redistribution summary

| Source | Can be in public repo? |
|---|---|
| Kenneth French (FF5/Mom/25-portfolios) | **No** — gitignored. Auto-downloadable. |
| `fja05680/sp500` constituents | **No** — gitignored. Auto-downloadable. |
| yfinance price cache | **No** — gitignored. Auto-derivable. |
| LSEG price targets | **No** — proprietary. Replicator must obtain independently. |
| LSEG holdings | **No** — proprietary. Replicator must obtain independently. |
| Derived `data/processed/` parquets | **No** — gitignored. Derivable from the inputs above (modulo Gaps G-1 and G-3). |
| `data/outputs/{tables,figures}/` | **Yes** — these are paper artefacts, tracked in git. |

For academic peer-review purposes, the author can share processed
parquets (especially `analysis_panel.parquet`) directly via email, within
LSEG terms.
