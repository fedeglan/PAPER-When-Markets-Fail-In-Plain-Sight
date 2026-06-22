"""Smoke tests: package imports cleanly and public API signatures are stable.

These tests are the first line of defense against accidental API breakage
during refactors. If a future commit changes a public function's
signature, this file will fail and force the change to be intentional.
"""
from __future__ import annotations

import inspect


def test_config_imports():
    import config

    # Sanity: the four load-bearing thresholds documented in the paper
    assert hasattr(config, "MIN_HISTORY_QUARTERS")
    assert hasattr(config, "MAX_UPSIDE_RAW")
    assert hasattr(config, "MIN_PRICE_CLOSE")
    assert hasattr(config, "MIN_EFFECT_SIZE_BPS")
    assert config.MIN_HISTORY_QUARTERS >= 1
    assert config.MAX_UPSIDE_RAW > 0


def test_signal_builder_public_api():
    from src.analysis import signal_builder

    expected = {
        "apply_quality_filters",
        "compute_relative_upside",
        "load_sp500_history",
        "is_sp500_member_vec",
    }
    actual = {n for n in dir(signal_builder) if not n.startswith("_")}
    missing = expected - actual
    assert not missing, f"public API missing: {missing}"


def test_double_sort_public_api():
    from src.analysis import double_sort

    expected = {
        "double_sort",
        "load_factors",
        "regress_alpha",
        "long_short_spread",
        "HORIZON_MONTHS",
    }
    actual = {n for n in dir(double_sort) if not n.startswith("_")}
    missing = expected - actual
    assert not missing, f"public API missing: {missing}"


def test_signature_stability():
    """Lock in current public function signatures.

    If you intentionally change a parameter, update this test.
    """
    from src.analysis.double_sort import double_sort, regress_alpha

    ds_params = list(inspect.signature(double_sort).parameters.keys())
    assert ds_params == [
        "panel",
        "upside_col",
        "qio_col",
        "return_col",
        "n_upside",
        "n_qio",
        "min_obs",
    ]

    ra_params = list(inspect.signature(regress_alpha).parameters.keys())
    assert ra_params == [
        "spread",
        "factors",
        "factor_cols",
        "nw_lags",
        "horizon_months",
    ]


def test_data_modules_import():
    """The two src.data downloaders should be import-clean (regression test
    for the broken-import bug fixed in Phase 2).
    """
    from src.data.french_loader import (  # noqa: F401
        download_french_factors,
        load_french_factors,
    )
    from src.data.sp500_universe import SP500Universe  # noqa: F401
