from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"
PROCESSED  = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"

# ── Subdirectory paths consumed by src/data downloaders ───────────────────
SP500_RAW_DIR  = RAW_DIR / "sp500_constituents"
FRENCH_RAW_DIR = RAW_DIR / "french"
PROCESSED_DIR  = PROCESSED                 # alias for src/data/sp500_universe.py

# ── Kenneth French Data Library base URL (consumed by french_loader) ──────
FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

# ── Paper identity ─────────────────────────────────────────────────────────
PAPER_TITLE    = "When Markets Fail in Plain Sight"
PAPER_SUBTITLE = ("Analyst Consensus, Institutional Constraints, "
                  "and Predictable Mispricings in the S&P 500")

# ── Sample ─────────────────────────────────────────────────────────────────
SAMPLE_START = "2010-01-01"
SAMPLE_END   = "2024-12-31"

# ── Signal construction ────────────────────────────────────────────────────
MIN_HISTORY_QUARTERS = 8     # min quarters before computing percentile rank
MAX_UPSIDE_RAW       = 2.0   # filter: cap at 200% absolute upside
MIN_PRICE_CLOSE      = 5.0   # filter: exclude penny stocks

# ── QIO thresholds ─────────────────────────────────────────────────────────
QIO_HIGH_THRESHOLD = 0.70    # above = high quasi-indexer ownership
QIO_LOW_THRESHOLD  = 0.50    # below = low quasi-indexer ownership

# ── Signal thresholds ──────────────────────────────────────────────────────
UPSIDE_PCT_HIGH = 0.90       # top decile = "obvious mispricing" event
UPSIDE_PCT_LOW  = 0.10       # bottom decile = analysts unusually pessimistic

# ── Forward return horizons (trading days) ─────────────────────────────────
HORIZONS = {
    "3m":  63,
    "6m":  126,
    "12m": 252,
    "24m": 504,
}

# ── Robustness ─────────────────────────────────────────────────────────────
TRANSACTION_COST_BPS   = 20    # round-trip, realistic for institutional
N_PLACEBO_PERMUTATIONS = 500

# ── Pre-specified minimum effect (do not change after seeing results) ──────
MIN_EFFECT_SIZE_BPS = 50
