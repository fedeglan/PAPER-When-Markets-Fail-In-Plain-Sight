"""Synthetic-data tests for src.analysis.signal_builder.

Each test uses a tiny hand-crafted DataFrame so the expected output can
be computed by inspection. No network access, no parquet files needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from src.analysis.signal_builder import (
    apply_quality_filters,
    compute_relative_upside,
    is_sp500_member_vec,
)


# ── apply_quality_filters ──────────────────────────────────────────────────


def test_apply_quality_filters_drops_nan_pt_std():
    df = pd.DataFrame(
        {
            "pt_std": [0.5, np.nan, 0.3],
            "upside_raw": [0.1, 0.2, 0.4],
            "price_close": [50.0, 50.0, 50.0],
        }
    )
    out = apply_quality_filters(df)
    assert len(out) == 2
    assert out["pt_std"].notna().all()


def test_apply_quality_filters_drops_nan_upside():
    df = pd.DataFrame(
        {
            "pt_std": [0.5, 0.3],
            "upside_raw": [np.nan, 0.4],
            "price_close": [50.0, 50.0],
        }
    )
    out = apply_quality_filters(df)
    assert len(out) == 1


def test_apply_quality_filters_drops_extreme_upside():
    """upside_raw >= MAX_UPSIDE_RAW must be filtered."""
    df = pd.DataFrame(
        {
            "pt_std": [0.5, 0.5, 0.5],
            "upside_raw": [0.5, config.MAX_UPSIDE_RAW, -3.0],
            "price_close": [50.0, 50.0, 50.0],
        }
    )
    out = apply_quality_filters(df)
    assert len(out) == 1
    assert out["upside_raw"].iloc[0] == pytest.approx(0.5)


def test_apply_quality_filters_drops_penny_stocks():
    """price_close <= MIN_PRICE_CLOSE must be filtered."""
    df = pd.DataFrame(
        {
            "pt_std": [0.5, 0.5, 0.5],
            "upside_raw": [0.1, 0.1, 0.1],
            "price_close": [50.0, config.MIN_PRICE_CLOSE, 1.0],
        }
    )
    out = apply_quality_filters(df)
    assert len(out) == 1
    assert out["price_close"].iloc[0] == pytest.approx(50.0)


def test_apply_quality_filters_returns_copy():
    """Mutating the output must not affect the input."""
    df = pd.DataFrame(
        {
            "pt_std": [0.5],
            "upside_raw": [0.1],
            "price_close": [50.0],
        }
    )
    out = apply_quality_filters(df)
    out["pt_std"] = 999.0
    assert df["pt_std"].iloc[0] == pytest.approx(0.5)


# ── compute_relative_upside ────────────────────────────────────────────────


def test_compute_relative_upside_under_min_history_returns_nan():
    """Rows before reaching MIN_HISTORY_QUARTERS observations must be NaN."""
    n = config.MIN_HISTORY_QUARTERS - 1
    df = pd.DataFrame(
        {
            "ticker": ["A"] * n,
            "date": pd.date_range("2020-01-01", periods=n, freq="QE"),
            "upside_raw": np.linspace(0.1, 0.5, n),
        }
    )
    out = compute_relative_upside(df)
    assert out["upside_pct"].isna().all()


def test_compute_relative_upside_known_value_at_threshold():
    """At position MIN_HISTORY_QUARTERS - 1 (0-indexed), the rank is the
    fraction of the full history at-or-below the current value."""
    h = config.MIN_HISTORY_QUARTERS
    # Construct a series where we know the rank at the threshold position.
    # Values: [0.1, 0.2, 0.3, ..., (h-1)*0.1, 0.4]
    # The last value (0.4) is at position h-1; the prior history has values
    # 0.1, 0.2, ..., (h-1)*0.1. Among the full window of h values
    # [0.1, 0.2, 0.3, ..., (h-1)*0.1, 0.4], we count how many are <= 0.4.
    raw = list(np.round(np.arange(1, h) * 0.1, 6)) + [0.4]
    expected_rank = sum(1 for v in raw if v <= 0.4) / h

    df = pd.DataFrame(
        {
            "ticker": ["A"] * h,
            "date": pd.date_range("2020-01-01", periods=h, freq="QE"),
            "upside_raw": raw,
        }
    )
    out = compute_relative_upside(df)
    last = out["upside_pct"].iloc[-1]
    assert last == pytest.approx(expected_rank, abs=1e-9)


def test_compute_relative_upside_max_value_yields_one():
    """When the current value is the max so far, rank should be 1.0."""
    h = config.MIN_HISTORY_QUARTERS
    raw = list(range(1, h + 1))  # strictly increasing
    df = pd.DataFrame(
        {
            "ticker": ["A"] * h,
            "date": pd.date_range("2020-01-01", periods=h, freq="QE"),
            "upside_raw": raw,
        }
    )
    out = compute_relative_upside(df)
    assert out["upside_pct"].iloc[-1] == pytest.approx(1.0)


def test_compute_relative_upside_pit_no_lookahead():
    """Future values must NOT affect a past row's rank.

    Build two panels identical up to position h-1; the second has a
    huge value appended in the future. The rank at position h-1 must
    be the same in both.
    """
    h = config.MIN_HISTORY_QUARTERS
    base_raw = list(np.linspace(0.1, 1.0, h))

    df_a = pd.DataFrame(
        {
            "ticker": ["A"] * h,
            "date": pd.date_range("2020-01-01", periods=h, freq="QE"),
            "upside_raw": base_raw,
        }
    )
    df_b = pd.DataFrame(
        {
            "ticker": ["A"] * (h + 1),
            "date": pd.date_range("2020-01-01", periods=h + 1, freq="QE"),
            "upside_raw": base_raw + [99.0],  # future huge value
        }
    )
    rank_a = compute_relative_upside(df_a)["upside_pct"].iloc[h - 1]
    rank_b = compute_relative_upside(df_b)["upside_pct"].iloc[h - 1]
    assert rank_a == pytest.approx(rank_b, abs=1e-12)


# ── is_sp500_member_vec ────────────────────────────────────────────────────


def test_is_sp500_member_vec_basic():
    sp500_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01"]),
            "member_set": [
                frozenset({"AAA", "BBB"}),
                frozenset({"AAA", "CCC"}),  # BBB removed, CCC added
                frozenset({"AAA", "CCC", "DDD"}),
            ],
        }
    )
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    dates = pd.to_datetime(["2020-02-15"] * 4)
    out = is_sp500_member_vec(tickers, dates, sp500_df)
    # On 2020-02-15 the relevant snapshot is 2020-01-01 = {AAA, BBB}
    assert out == [True, True, False, False]


def test_is_sp500_member_vec_before_first_snapshot_returns_false():
    sp500_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"]),
            "member_set": [frozenset({"AAA"})],
        }
    )
    out = is_sp500_member_vec(["AAA"], pd.to_datetime(["2019-01-01"]), sp500_df)
    assert out == [False]
