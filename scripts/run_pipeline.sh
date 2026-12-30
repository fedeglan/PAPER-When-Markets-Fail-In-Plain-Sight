#!/usr/bin/env bash
# End-to-end pipeline driver for "When Markets Fail in Plain Sight".
#
# Assumes:
#   - You are in the repo root.
#   - Python 3.14 with the pinned environment is active
#       (see README.md §Quick start).
#   - Raw data is in place at data/raw/{lseg_price_targets,lseg_ownership,
#       sp500_constituents,french}/   (see DATA.md).
#   - The QIO panel is in place at
#       data/processed/ownership_panel_lseg_final.parquet
#     (see REPRODUCIBILITY.md §4 Gap G-1).
#
# Outputs are written under data/processed/ (intermediates) and
# data/outputs/ (paper tables, figures, master summary).

set -euo pipefail
cd "$(dirname "$0")/.."

run() {
    local script="$1"
    echo
    echo "==========================================================="
    echo "▶  $script"
    echo "==========================================================="
    python "$script"
}

run notebooks/01_signal_construction.py
run notebooks/02_qio_merge.py
run notebooks/03_forward_returns.py
run notebooks/04_main_analysis.py
run notebooks/05_alpha_by_horizon.py
run notebooks/06_figure_heatmap.py
run notebooks/07_event_study.py
run notebooks/08_robustness.py
run notebooks/08b_robustness_reclassify.py
# Results reported in the paper: alphas, data checks, 500-draw placebo, tables
export PYTHONPATH=.
run notebooks/10_revision_alphas.py
run notebooks/11_revision_checks.py
run notebooks/12_revision_placebo.py
run notebooks/13_paper_tables.py
run notebooks/09_master_summary.py

echo
echo "==========================================================="
echo "✓  Pipeline complete. See data/outputs/ for tables/figures."
echo "==========================================================="
