"""
Kenneth French Data Library loader.

Downloads and parses Fama-French factor files (FF5, MOM, BAB) and
large-cap sorted portfolios. Handles zip extraction, YYYYMM date parsing,
and conversion to decimal returns.

Usage:
    download_french_factors(["F-F_Research_Data_5_Factors_2x3"], dest_dir)
    factors = load_french_factors(dest_dir)
"""

import io
import logging
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

# French Data Library file names (without .zip extension)
FRENCH_FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3",
    "mom": "F-F_Momentum_Factor",
    "size_bm": "25_Portfolios_5x5",
    "size_op": "25_Portfolios_ME_OP_5x5",
}


def _parse_french_csv(raw_text: str, file_key: str) -> pd.DataFrame:
    """
    Parse a French Data Library CSV from raw text.

    The files have a header section, then monthly data (YYYYMM rows),
    then often annual data below. We extract only the monthly section.
    """
    lines = raw_text.strip().split("\n")

    # Find the start of the monthly data: first line where the first
    # token is a 6-digit integer (YYYYMM)
    data_start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        first_token = stripped.split(",")[0].strip()
        if first_token.isdigit() and len(first_token) == 6:
            data_start = i
            break

    if data_start is None:
        raise ValueError(f"Could not find YYYYMM data start in {file_key}")

    # Header row is the line just before the data block (or the last
    # non-empty, non-YYYYMM line before data_start)
    header_idx = data_start - 1
    while header_idx >= 0 and not lines[header_idx].strip():
        header_idx -= 1

    header_line = lines[header_idx].strip()
    columns = [c.strip() for c in header_line.split(",")]

    # Read data rows until we hit a blank line or non-YYYYMM row
    data_rows = []
    for i in range(data_start, len(lines)):
        stripped = lines[i].strip()
        if not stripped:
            break
        first_token = stripped.split(",")[0].strip()
        if not first_token.isdigit() or len(first_token) != 6:
            break
        data_rows.append(stripped)

    csv_text = ",".join(columns) + "\n" + "\n".join(data_rows)
    df = pd.read_csv(io.StringIO(csv_text))

    # Rename the first column to 'date'
    df.rename(columns={df.columns[0]: "date"}, inplace=True)
    df["date"] = df["date"].astype(str).str.strip()

    # Parse YYYYMM -> month-end datetime
    df["date"] = pd.to_datetime(df["date"], format="%Y%m") + pd.offsets.MonthEnd(0)
    df.set_index("date", inplace=True)

    # Convert from percentage to decimal
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols] / 100.0

    # Clean column names: strip whitespace
    df.columns = [c.strip() for c in df.columns]

    return df


def download_french_factors(
    factor_names: Optional[list[str]] = None,
    dest_dir: Path = config.FRENCH_RAW_DIR,
) -> dict[str, pd.DataFrame]:
    """
    Download factor data from Kenneth French's Data Library.

    Downloads zip files, extracts CSVs, parses YYYYMM dates, and converts
    from percentage to decimal returns.

    Args:
        factor_names: List of keys from FRENCH_FILES to download. If None,
            downloads all files in FRENCH_FILES.
        dest_dir: Local directory to save downloaded files.

    Returns:
        Dict mapping factor name -> DataFrame with DatetimeIndex (month-end)
        and decimal returns.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if factor_names is None:
        factor_names = list(FRENCH_FILES.keys())

    results = {}

    for key in factor_names:
        if key not in FRENCH_FILES:
            logger.warning(f"Unknown factor key: {key}, skipping")
            continue

        filename = FRENCH_FILES[key]
        url = f"{config.FRENCH_BASE_URL}{filename}_CSV.zip"
        parquet_path = dest_dir / f"{key}.parquet"

        logger.info(f"Downloading {key} from {url}")
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        # Extract CSV from zip
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".CSV") or n.endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found in zip for {key}")
            raw_text = zf.read(csv_names[0]).decode("utf-8", errors="replace")

        df = _parse_french_csv(raw_text, key)
        df.to_parquet(parquet_path)
        results[key] = df
        logger.info(f"  {key}: {len(df)} months, {df.index.min()} to {df.index.max()}")

    return results


def load_french_factors(
    dest_dir: Path = config.FRENCH_RAW_DIR,
) -> dict[str, pd.DataFrame]:
    """
    Load previously downloaded French factor data from parquet files.

    Args:
        dest_dir: Directory containing saved parquet files.

    Returns:
        Dict mapping factor name -> DataFrame.
    """
    dest_dir = Path(dest_dir)
    results = {}

    for key in FRENCH_FILES:
        parquet_path = dest_dir / f"{key}.parquet"
        if parquet_path.exists():
            results[key] = pd.read_parquet(parquet_path)
            logger.info(f"Loaded {key}: {len(results[key])} months")
        else:
            logger.warning(f"Parquet not found for {key}: {parquet_path}")

    return results


def build_qmj_proxy_from_french(
    factors: dict[str, pd.DataFrame],
) -> pd.Series:
    """
    Construct a QMJ proxy from French large-cap profitability-sorted portfolios.

    Uses the 25 ME x OP (size x operating profitability) portfolios.
    Long top 20% profitability in the big-cap group (Big/Hi OP),
    short bottom 20% profitability in the big-cap group (Big/Lo OP).
    This approximates quality-minus-junk within the large-cap universe.

    The 5x5 ME_OP portfolios have columns like:
    'SMALL LoBM', ..., 'BIG HiBM' for size_bm, or equivalently
    for size_op we look for the Big-cap, Hi/Lo OP quintiles.

    Args:
        factors: Dict of French factor DataFrames (must include 'size_op').

    Returns:
        Monthly return series for the QMJ proxy factor.
    """
    if "size_op" not in factors:
        raise ValueError("'size_op' factor required for QMJ proxy construction")

    op = factors["size_op"].copy()

    # The 25 ME x OP portfolio columns follow the pattern:
    # "SMALL LoOP", "ME1 OP2", ..., "BIG HiOP" (or similar naming)
    # We need to find the big-cap, high-OP and big-cap, low-OP columns.
    cols = op.columns.tolist()
    logger.info(f"size_op columns: {cols}")

    # Identify big-cap high-profitability and big-cap low-profitability
    # The French 5x5 ME_OP value-weighted portfolios have columns named like:
    # 'SMALL LoOP', 'ME1 OP2', 'ME1 OP3', 'ME1 OP4', 'SMALL HiOP',
    # 'ME2 OP1', ..., 'BIG LoOP', 'ME5 OP2', ..., 'BIG HiOP'
    # But actual naming varies. Let's be flexible.

    # Strategy: the last 5 columns are typically the Big (ME5) quintile
    # sorted by OP from low to high. But the naming is inconsistent.
    # A safer approach: look for columns containing "BIG" or the 5th size group.

    big_hi = None
    big_lo = None

    for col in cols:
        col_upper = col.upper().strip()
        if "BIG" in col_upper and ("HIOP" in col_upper.replace(" ", "") or "HI" in col_upper):
            big_hi = col
        if "BIG" in col_upper and ("LOOP" in col_upper.replace(" ", "") or "LO" in col_upper):
            big_lo = col

    # Fallback: if the columns are numbered (like in some vintages),
    # take the last row of the 5x5 grid
    if big_hi is None or big_lo is None:
        # The 25 portfolios are arranged as 5 size groups x 5 OP groups
        # Last 5 columns = biggest size quintile, sorted by OP
        if len(cols) >= 25:
            big_lo = cols[20]  # Big, lowest OP
            big_hi = cols[24]  # Big, highest OP
            logger.info(f"Using positional columns: big_lo={big_lo}, big_hi={big_hi}")
        else:
            raise ValueError(
                f"Cannot identify Big/HiOP and Big/LoOP from columns: {cols}"
            )

    logger.info(f"QMJ proxy: long {big_hi}, short {big_lo}")

    qmj_proxy = op[big_hi] - op[big_lo]
    qmj_proxy.name = "QMJ_proxy"

    return qmj_proxy
