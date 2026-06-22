"""Invariants on the published pipeline outputs.

These tests load `data/processed/analysis_panel.parquet` (and the
French factor parquets) if available and verify that the headline
numbers in the paper still hold. They are skipped automatically when
the data files are not present, so CI passes without them.

Run them locally after `bash scripts/run_pipeline.sh` to verify
end-to-end numerical consistency.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

PANEL_PATH = Path("data/processed/analysis_panel.parquet")
FF5_PATH = Path("data/raw/french/ff5.parquet")
MOM_PATH = Path("data/raw/french/mom.parquet")

PANEL_PRESENT = PANEL_PATH.exists()
FACTORS_PRESENT = FF5_PATH.exists() and MOM_PATH.exists()


@pytest.mark.skipif(not PANEL_PRESENT, reason=f"{PANEL_PATH} not found")
def test_analysis_panel_shape():
    df = pd.read_parquet(PANEL_PATH)
    assert len(df) == 21846, f"expected 21,846 ticker-quarters, got {len(df):,}"


@pytest.mark.skipif(not PANEL_PRESENT, reason=f"{PANEL_PATH} not found")
def test_analysis_panel_date_range():
    df = pd.read_parquet(PANEL_PATH)
    assert df["date"].min().year == 2010
    assert df["date"].max().year == 2024


@pytest.mark.skipif(not PANEL_PRESENT, reason=f"{PANEL_PATH} not found")
def test_analysis_panel_required_columns():
    df = pd.read_parquet(PANEL_PATH)
    required = {
        "ticker",
        "date",
        "upside_pct",
        "qio",
        "fwd_return_3m",
        "fwd_return_6m",
        "fwd_return_12m",
        "fwd_return_24m",
    }
    missing = required - set(df.columns)
    assert not missing, f"required columns missing: {missing}"


@pytest.mark.skipif(
    not (PANEL_PRESENT and FACTORS_PRESENT),
    reason="analysis_panel.parquet or French factor parquets not found",
)
def test_headline_six_month_alpha():
    """Reproduce the paper's headline 6-month alpha (≈ 949 bps, *t* > 3).

    Tolerance ±15 bps allows for any small numerical drift between
    library versions while still catching real regressions.
    """
    from src.analysis.double_sort import (
        HORIZON_MONTHS,
        double_sort,
        load_factors,
        long_short_spread,
        regress_alpha,
    )

    panel = pd.read_parquet(PANEL_PATH)
    factors = load_factors()

    ds = double_sort(panel, return_col="fwd_return_6m")
    spread = long_short_spread(ds)
    result = regress_alpha(
        spread, factors, horizon_months=HORIZON_MONTHS["6m"]
    )

    assert result["alpha_bps"] == pytest.approx(949, abs=15), (
        f"6m alpha drifted: expected ~949 bps, got {result['alpha_bps']:.1f}"
    )
    assert result["t_stat"] > 3.0, (
        f"6m alpha t-statistic dropped below 3.0: got {result['t_stat']:.2f}"
    )
