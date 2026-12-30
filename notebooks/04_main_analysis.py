"""Step 4: Main analysis — double sort + FF5+MOM alpha.

Produces:
  data/outputs/tables/table1_four_quadrants.csv
  data/outputs/tables/table2_alpha.csv

12-month cumulative-window alpha with ownership from 30 June. The paper's
tables come from notebooks 10-13, which use ownership from 15 August.
"""
from __future__ import annotations

import pandas as pd

import config
from src.analysis.double_sort import (
    double_sort,
    load_factors,
    long_short_spread,
    regress_alpha,
)


def main() -> None:
    panel = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    print(f"Loaded analysis panel: {len(panel):,} rows")

    ds = double_sort(panel)
    print(f"Double-sort cells: {len(ds):,}")

    # Table 1 — average 12m forward return per cell
    table = (
        ds.groupby(["upside_quintile", "qio_tercile"])["ret"]
        .mean()
        .unstack("qio_tercile")
        [["LOW", "MED", "HIGH"]]
    )
    table_pct = (table * 100).round(2)
    print("\nTABLE 1 — Avg 12m forward return (%) by cell")
    print(table_pct.to_string())

    spread_bps_simple = (table.loc[5, "HIGH"] - table.loc[5, "LOW"]) * 10000
    print(f"\nRaw spread (Q5 HIGH - Q5 LOW), 12m level: {spread_bps_simple:.0f} bps")

    table_pct.to_csv(config.OUTPUT_DIR / "tables" / "table1_four_quadrants.csv")

    # Table 2 — factor-adjusted alpha of the key interaction spread
    factors = load_factors()
    spread = long_short_spread(ds)
    print(f"\nSpread series: {len(spread)} quarterly obs, "
          f"{spread.index.min().date()} - {spread.index.max().date()}")
    result = regress_alpha(spread, factors, horizon_months=12)
    print("\nTABLE 2 — Risk-adjusted alpha (FF5+MOM, HAC NW(6))")
    print(f"  Alpha:  {result['alpha_bps']:.0f} bps/year, t={result['t_stat']:.2f}")
    print(f"  N (months): {result['n']}, R^2={result['r2']:.3f}")
    print(f"  Loadings:   {result['loadings']}")
    print(f"  Significant at 5% (|t|>1.96): {abs(result['t_stat']) > 1.96}")

    pd.DataFrame(
        [
            {
                "alpha_bps": result["alpha_bps"],
                "t_stat": result["t_stat"],
                "n": result["n"],
                "r2": result["r2"],
                **{f"b_{k}": v for k, v in result["loadings"].items()},
            }
        ]
    ).to_csv(config.OUTPUT_DIR / "tables" / "table2_alpha.csv", index=False)

    # Diagnostic: leg-level alphas (Q5 HIGH alone, Q5 LOW alone, minus market)
    q5_high = ds[(ds["upside_quintile"] == 5) & (ds["qio_tercile"] == "HIGH")]\
        .set_index("date")["ret"]
    q5_low = ds[(ds["upside_quintile"] == 5) & (ds["qio_tercile"] == "LOW")]\
        .set_index("date")["ret"]
    print("\nLeg-level alphas (each vs FF5+MOM):")
    for name, s in [("Q5 HIGH", q5_high), ("Q5 LOW", q5_low)]:
        r = regress_alpha(s, factors, horizon_months=12)
        print(f"  {name}: alpha={r['alpha_bps']:.0f} bps/yr, t={r['t_stat']:.2f}, n={r['n']}")


if __name__ == "__main__":
    main()
