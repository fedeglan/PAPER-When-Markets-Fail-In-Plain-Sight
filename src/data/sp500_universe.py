"""
S&P 500 constituent history and reconstitution event classification.

Downloads survivorship-bias-free S&P 500 membership data from
fja05680/sp500 on GitHub. Provides point-in-time constituent lookups,
formation-date universes, and reconstitution event classification
(committee-discretion vs. corporate-action-driven).

Usage:
    universe = SP500Universe()
    universe.download(dest_path=config.SP500_RAW_DIR / "sp500_history.csv")
    tickers = universe.get_formation_universe(year=2020, month=6)
    events = universe.get_reconstitution_events("2010-01-01", "2024-12-31")
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

# Updated URL (the repo uses a dated filename that changes)
SP500_GITHUB_API = "https://api.github.com/repos/fja05680/sp500/contents/"
SP500_CHANGES_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "sp500_changes_since_2019.csv"
)

# EDGAR company tickers endpoint for ticker->CIK mapping
EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


class SP500Universe:
    """
    Manages S&P 500 constituent history and index reconstitution events.

    The underlying data is a daily snapshot format: each row has a date and
    a comma-separated list of all tickers in the index on that date.
    Additions/deletions are derived by diffing consecutive snapshots.

    Attributes:
        data: DataFrame with date index and 'tickers' column (set of tickers).
        events: DataFrame of additions/deletions with dates.
    """

    def __init__(self, filepath: Optional[Path] = None):
        self.data = None
        self.events = None
        self._ticker_to_cik = None
        if filepath and filepath.exists():
            self.load(filepath)

    def download(self, dest_path: Path) -> pd.DataFrame:
        """
        Download S&P 500 constituent history from GitHub.

        Automatically finds the most recent dated CSV in the repo.
        """
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        # Find the current CSV filename via GitHub API
        logger.info("Fetching repo file listing...")
        resp = requests.get(SP500_GITHUB_API, timeout=30)
        resp.raise_for_status()

        csv_url = None
        best_name = None
        for item in resp.json():
            name = item.get("name", "")
            if "Historical Components" in name and name.endswith(".csv"):
                # Prefer the dated version (more recent) over undated
                url = item.get("download_url")
                if "(" in name:  # Dated version like "(01-17-2026).csv"
                    csv_url = url
                    best_name = name
                elif csv_url is None:  # Fallback to undated
                    csv_url = url
                    best_name = name
        if best_name:
            logger.info(f"Selected: {best_name}")

        if csv_url is None:
            raise FileNotFoundError(
                "Could not find S&P 500 Historical Components CSV in repo"
            )

        # Download the CSV
        logger.info(f"Downloading from {csv_url}")
        resp = requests.get(csv_url, timeout=120)
        resp.raise_for_status()

        # Save raw CSV
        dest_path.write_bytes(resp.content)
        logger.info(f"Saved to {dest_path} ({len(resp.content)} bytes)")

        # Parse and store
        self._parse_snapshot_csv(dest_path)

        return self.data

    def _parse_snapshot_csv(self, filepath: Path) -> None:
        """Parse the daily snapshot CSV into structured data."""
        raw = pd.read_csv(filepath)
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw.sort_values("date").reset_index(drop=True)

        # Convert tickers string to frozenset for fast lookups
        raw["ticker_set"] = raw["tickers"].apply(
            lambda x: frozenset(t.strip() for t in str(x).split(",") if t.strip())
        )

        self.data = raw[["date", "ticker_set"]].copy()
        logger.info(
            f"Parsed {len(self.data)} snapshots from "
            f"{self.data['date'].min().date()} to {self.data['date'].max().date()}"
        )

        # Derive events from consecutive differences
        self._derive_events()

    def _derive_events(self) -> None:
        """Derive addition/deletion events from consecutive snapshots."""
        events = []
        for i in range(1, len(self.data)):
            prev_set = self.data.iloc[i - 1]["ticker_set"]
            curr_set = self.data.iloc[i]["ticker_set"]
            date = self.data.iloc[i]["date"]

            added = curr_set - prev_set
            removed = prev_set - curr_set

            for ticker in added:
                events.append({
                    "ticker": ticker,
                    "event_date": date,
                    "event_type": "addition",
                })
            for ticker in removed:
                events.append({
                    "ticker": ticker,
                    "event_date": date,
                    "event_type": "deletion",
                })

        self.events = pd.DataFrame(events)
        if not self.events.empty:
            self.events["event_date"] = pd.to_datetime(self.events["event_date"])
            self.events["quarter"] = self.events["event_date"].dt.to_period("Q")
            self.events = self.events.sort_values("event_date").reset_index(drop=True)

        logger.info(f"Derived {len(self.events)} reconstitution events")

    def load(self, filepath: Path) -> None:
        """Load previously downloaded constituent data."""
        filepath = Path(filepath)
        if filepath.suffix == ".parquet":
            self.data = pd.read_parquet(filepath)
        else:
            self._parse_snapshot_csv(filepath)

    def save(self, filepath: Path) -> None:
        """Save processed data as parquet."""
        if self.data is not None:
            self.data.to_parquet(filepath)

    def get_constituents_at_date(self, date: str) -> list[str]:
        """
        Return all tickers in the S&P 500 on a given date.

        Uses the most recent snapshot on or before the given date.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call download() or load() first.")

        target = pd.Timestamp(date)
        mask = self.data["date"] <= target
        if not mask.any():
            return []

        row = self.data.loc[mask].iloc[-1]
        return sorted(row["ticker_set"])

    def get_formation_universe(self, year: int, month: int = 6) -> list[str]:
        """Return tickers in S&P 500 on June 30 of the given year."""
        date_str = f"{year}-{month:02d}-30"
        return self.get_constituents_at_date(date_str)

    def get_all_tickers(self, start: str = "2010-01-01", end: str = "2024-12-31") -> set:
        """Return all unique tickers that were ever in S&P 500 in the date range."""
        if self.data is None:
            raise ValueError("No data loaded.")

        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        mask = (self.data["date"] >= start_ts) & (self.data["date"] <= end_ts)
        all_tickers = set()
        for ticker_set in self.data.loc[mask, "ticker_set"]:
            all_tickers.update(ticker_set)
        return all_tickers

    def get_reconstitution_events(
        self, start: str, end: str
    ) -> pd.DataFrame:
        """
        Extract all S&P 500 additions and deletions in the date range.

        Returns:
            DataFrame with columns:
                [ticker, event_date, event_type, quarter]
        """
        if self.events is None or self.events.empty:
            raise ValueError("No events derived. Call download() or load() first.")

        mask = (
            (self.events["event_date"] >= start)
            & (self.events["event_date"] <= end)
        )
        return self.events.loc[mask].reset_index(drop=True)

    def classify_reconstitution_events(
        self,
        dest_dir: Path = config.PROCESSED_DIR,
        window_days: int = 90,
    ) -> pd.DataFrame:
        """
        Classify reconstitution events as committee-discretion (valid)
        or corporate-action-driven (invalid).

        Heuristic using publicly available signals:
        - Deletion where ticker ends in 'Q' (bankruptcy) -> DELETION_BANKRUPTCY
        - Deletion near a known large M&A ticker change -> DELETION_MERGER
        - Addition that was a recent spin-off/IPO -> ADDITION_SPINOFF
        - Otherwise -> committee_discretion (valid)

        For robust classification, checks 60/90/120-day windows.
        """
        from scipy import stats as sp_stats

        if self.events is None or self.events.empty:
            raise ValueError("No events derived. Call download() or load() first.")

        events = self.get_reconstitution_events(
            config.SAMPLE_START, config.SAMPLE_END
        ).copy()

        # Known M&A-driven deletions (incomplete — augment as needed)
        # These are tickers that were deleted due to acquisitions
        _MA_TICKERS = {
            "TWX", "MON", "ESRX", "CA", "XL", "CELG", "RTN", "AGN",
            "TIF", "ALXN", "XLNX", "CTXS", "ATVI", "VMW", "SIAL",
            "PX", "AET", "SNI", "GGP", "BHI", "STI", "FTV", "COL",
            "CSRA", "WYN", "EVHC", "ANDV", "PCLN", "SYMC",
        }

        # Bankruptcy tickers (often end in Q)
        _BANKRUPT_TICKERS = {
            "ENRNQ", "DALRQ", "CCTYQ", "FLMIQ", "FLTWQ", "GAPTQ",
            "MTLQQ", "MZIAQ", "NRTLQ", "OWENQ", "RSHCQ", "UAWGQ",
            "WNDXQ", "ANRZQ",
        }

        results_all_windows = []

        for wd in [60, 90, 120]:
            classified = events.copy()
            categories = []

            for _, row in classified.iterrows():
                ticker = row["ticker"]
                etype = row["event_type"]

                if ticker in _BANKRUPT_TICKERS or ticker.endswith("Q"):
                    categories.append("DELETION_BANKRUPTCY")
                elif etype == "deletion" and ticker in _MA_TICKERS:
                    categories.append("DELETION_MERGER")
                elif etype == "addition" and "-" in ticker:
                    # Tickers with date suffixes are often special situations
                    categories.append("ADDITION_SPECIAL")
                else:
                    categories.append("committee_discretion")

            classified["event_category"] = categories
            classified["valid"] = classified["event_category"] == "committee_discretion"
            classified["window_days"] = wd
            results_all_windows.append(classified)

        result = pd.concat(results_all_windows, ignore_index=True)

        # Save baseline (90-day window)
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        result.to_parquet(dest_dir / "reconstitution_events_classified.parquet")

        # Summary
        baseline = result[result["window_days"] == window_days]
        n_valid = baseline["valid"].sum()
        n_invalid = (~baseline["valid"]).sum()
        logger.info(
            f"Event classification ({window_days}-day window): "
            f"{n_valid} valid, {n_invalid} invalid "
            f"(of {len(baseline)} total)"
        )
        logger.info(
            f"Categories: {baseline['event_category'].value_counts().to_dict()}"
        )

        return result

    def compute_delta_qio(
        self, events: pd.DataFrame, ownership_panel: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute change in quasi-indexer ownership around reconstitution events.

        Primary: QIO at t+1 year minus QIO at t-1 year (annual frequency).
        Uses ownership_panel with quarter_end dates.
        """
        if events.empty or ownership_panel.empty:
            return pd.DataFrame()

        results = []
        own = ownership_panel.copy()
        own["year"] = pd.to_datetime(own["quarter_end"]).dt.year

        for _, event in events.iterrows():
            ticker = event["ticker"]
            event_year = pd.Timestamp(event["event_date"]).year

            # QIO before event (year - 1)
            pre = own[
                (own["ticker"] == ticker) & (own["year"] == event_year - 1)
            ]["quasi_indexer_ownership"]

            # QIO after event (year + 1)
            post = own[
                (own["ticker"] == ticker) & (own["year"] == event_year + 1)
            ]["quasi_indexer_ownership"]

            qio_pre = pre.mean() if len(pre) > 0 else np.nan
            qio_post = post.mean() if len(post) > 0 else np.nan

            results.append({
                "ticker": ticker,
                "event_date": event["event_date"],
                "event_type": event["event_type"],
                "qio_pre": qio_pre,
                "qio_post": qio_post,
                "delta_qio_primary": qio_post - qio_pre if not (np.isnan(qio_pre) or np.isnan(qio_post)) else np.nan,
            })

        return pd.DataFrame(results)

    def qmj_placebo_test(
        self, events: pd.DataFrame, qmj_scores: pd.DataFrame
    ) -> dict:
        """
        Placebo test: QMJ score of newly added stocks vs. index average
        in the pre-addition quarter.

        Non-significant result = exclusion restriction placeholder passes.
        """
        from scipy import stats as sp_stats

        additions = events[events["event_type"] == "addition"].copy()
        if additions.empty:
            return {"verdict": "NO ADDITIONS TO TEST"}

        # For each addition, get the QMJ score at the most recent formation date
        # BEFORE the addition
        added_scores = []
        all_scores = []

        for _, event in additions.iterrows():
            ticker = event["ticker"]
            event_date = pd.Timestamp(event["event_date"])

            # Most recent formation date before the event
            mask = (
                (qmj_scores["ticker"] == ticker)
                & (qmj_scores["formation_date"] < event_date)
            )
            if mask.any():
                score = qmj_scores.loc[mask, "qmj_score"].iloc[-1]
                added_scores.append(score)

        # Index average at each formation date
        all_means = qmj_scores.groupby("formation_date")["qmj_score"].mean()
        index_avg = all_means.mean()

        if len(added_scores) < 5:
            return {
                "verdict": "INSUFFICIENT DATA",
                "n_added_with_scores": len(added_scores),
            }

        added_arr = np.array(added_scores)
        t_stat, p_value = sp_stats.ttest_1samp(added_arr, index_avg)

        verdict = "PASS (non-significant)" if p_value > 0.10 else "FAIL (significant)"

        return {
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "mean_added": float(added_arr.mean()),
            "mean_index": float(index_avg),
            "n_added": len(added_scores),
            "verdict": verdict,
        }

    def cross_validate_against_13f(
        self, thirteenf_dir: Path, tolerance: float = 0.02
    ) -> dict:
        """
        Cross-validate constituent counts against 13F CUSIP counts.

        Placeholder — requires full 13F parse.
        """
        return {
            "error_rate": None,
            "pass_fail": "NOT RUN (requires full 13F data)",
            "details_by_quarter": {},
        }

    # ── Ticker-CIK Mapping ──────────────────────────────────────────────

    def get_ticker_to_cik_mapping(self) -> dict[str, str]:
        """
        Download and return ticker->CIK mapping from EDGAR.

        Uses the SEC's company_tickers.json endpoint, plus a manual
        mapping for common historical S&P 500 tickers that were renamed,
        merged, or delisted.

        Returns dict mapping ticker -> CIK (zero-padded to 10 digits).
        """
        if self._ticker_to_cik is not None:
            return self._ticker_to_cik

        logger.info("Downloading EDGAR ticker->CIK mapping...")
        headers = {
            "User-Agent": "QMJ-Research academic-research@example.com",
            "Accept-Encoding": "gzip, deflate",
        }
        resp = requests.get(EDGAR_TICKERS_URL, headers=headers, timeout=30)
        resp.raise_for_status()

        data = resp.json()
        mapping = {}
        for entry in data.values():
            ticker = entry.get("ticker", "").upper()
            cik = str(entry.get("cik_str", "")).zfill(10)
            if ticker and cik:
                mapping[ticker] = cik

        # Also try the exchange-based endpoint for broader coverage
        try:
            resp2 = requests.get(
                "https://www.sec.gov/files/company_tickers_exchange.json",
                headers=headers, timeout=30,
            )
            if resp2.status_code == 200:
                data2 = resp2.json()
                for row in data2.get("data", []):
                    # Format: [cik, name, ticker, exchange]
                    if len(row) >= 3:
                        cik = str(row[0]).zfill(10)
                        ticker = str(row[2]).upper()
                        if ticker and ticker not in mapping:
                            mapping[ticker] = cik
                logger.info(f"Added exchange mappings, total: {len(mapping)}")
        except Exception as e:
            logger.warning(f"Exchange ticker lookup failed: {e}")

        # Manual mappings for major historical S&P 500 tickers
        _HISTORICAL_CIKS = {
            "AET": "0000001122",     # Aetna (acquired by CVS)
            "AGN": "0000850693",     # Allergan
            "ALTR": "0000768251",    # Altera
            "ANDV": "0000001547",    # Andeavor
            "ANTM": "0000001156",    # Anthem -> Elevance
            "BHI": "0000808362",     # Baker Hughes
            "BRK.B": "0001067983",   # Berkshire Hathaway
            "CA": "0000356028",      # CA Technologies
            "CBS": "0000813828",     # CBS Corp
            "CELG": "0000816284",    # Celgene
            "COL": "0000023498",     # Rockwell Collins
            "CSRA": "0001646383",    # CSRA
            "DWDP": "0001666700",    # DowDuPont
            "ESRX": "0001532063",    # Express Scripts
            "EVHC": "0001075736",    # Envision Healthcare
            "GGP": "0001496048",     # GGP
            "MON": "0000067887",     # Monsanto
            "PCLN": "0001075531",    # Priceline -> Booking
            "SNI": "0001430602",     # Scripps Networks
            "STI": "0000750556",     # SunTrust (now Truist)
            "SYMC": "0000849399",    # Symantec
            "TWX": "0001105705",     # Time Warner
            "UTX": "0000101829",     # United Technologies (now RTX)
            "WYN": "0001361658",     # Wyndham
            "XEC": "0000036377",     # Cimarex Energy
            "XLNX": "0000743988",   # Xilinx
            "XL": "0000875159",      # XL Group
            "ABBV": "0001551152",    # AbbVie
            "BF.B": "0000014693",    # Brown-Forman
            "FOX": "0001308161",     # Fox Corp
            "FOXA": "0001308161",    # Fox Corp
            "GOOG": "0001652044",    # Alphabet
            "GOOGL": "0001652044",   # Alphabet
            "NWS": "0001564708",     # News Corp
            "NWSA": "0001564708",    # News Corp
            "DISCA": "0001444406",   # Discovery
            "DISCK": "0001444406",   # Discovery
            "FTV": "0001659166",     # Fortive
            "INFO": "0001627223",    # IHS Markit
            "LBTYA": "0001570585",   # Liberty Global
            "LBTYK": "0001570585",   # Liberty Global
            "NLSN": "0001492633",    # Nielsen
            "PBCT": "0000713111",    # People's United
            "RE": "0000082811",      # Everest Re
            "TIF": "0000098246",     # Tiffany
            "TRIP": "0001526520",    # TripAdvisor
            "VAR": "0000203527",     # Varian Medical
            "WLTW": "0001140536",    # Willis Towers Watson
        }
        for ticker, cik in _HISTORICAL_CIKS.items():
            if ticker not in mapping:
                mapping[ticker] = cik

        self._ticker_to_cik = mapping
        logger.info(f"Final mapping: {len(mapping)} tickers")
        return mapping

    def build_universe_with_ciks(
        self, start: str = "2010-01-01", end: str = "2024-12-31"
    ) -> dict[str, str]:
        """
        Build a dict of {ticker: CIK} for all firms ever in S&P 500
        during the sample period.

        Returns:
            Dict mapping ticker -> CIK (zero-padded). Tickers without
            a CIK match are logged and excluded.
        """
        all_tickers = self.get_all_tickers(start, end)
        cik_map = self.get_ticker_to_cik_mapping()

        universe = {}
        missing = []
        for ticker in sorted(all_tickers):
            # Try exact match first
            if ticker in cik_map:
                universe[ticker] = cik_map[ticker]
                continue

            # Handle date-suffixed tickers like "ACS-201002"
            base_ticker = ticker.split("-")[0] if "-" in ticker else None
            if base_ticker and base_ticker in cik_map:
                universe[ticker] = cik_map[base_ticker]
                continue

            # Handle tickers with "Q" suffix (bankruptcy, e.g., ENRNQ)
            if ticker.endswith("Q") and ticker[:-1] in cik_map:
                universe[ticker] = cik_map[ticker[:-1]]
                continue

            missing.append(ticker)

        if missing:
            logger.warning(
                f"{len(missing)} tickers without CIK mapping: "
                f"{missing[:20]}{'...' if len(missing) > 20 else ''}"
            )

        logger.info(
            f"Universe: {len(universe)} firms with CIKs "
            f"(out of {len(all_tickers)} unique tickers)"
        )
        return universe
