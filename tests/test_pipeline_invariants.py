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
REVISION_PRESENT = all(
    Path(f"data/processed/{name}.parquet").exists()
    for name in ("signal_panel", "price_history", "ownership_panel_lseg_final")
)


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
    not (REVISION_PRESENT and FACTORS_PRESENT),
    reason="signal, ownership, price or French factor parquets not found",
)
@pytest.mark.parametrize(
    "horizon,alpha,t_stat", [(6, 847, 2.47), (12, 364, 1.20)]
)
def test_headline_calendar_time_alpha(horizon, alpha, t_stat):
    """Pin the revised headline: calendar-time alpha,
    ownership available from 15 August. A regression check, not a target.
    """
    from src.analysis.revision_specs import Data, alpha_calendar, legs

    data = Data()
    result = alpha_calendar(data, legs(data.panels["15aug"]), horizon)

    assert result["alpha_bps"] == pytest.approx(alpha, abs=15)
    assert result["t_stat"] == pytest.approx(t_stat, abs=0.05)
