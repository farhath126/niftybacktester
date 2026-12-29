"""Run a reproducible end-to-end demo backtest using deterministic synthetic NIFTY data.

Demonstrates the exact v1 rule (0.5% expiry risk budget -> skipped trades logged cleanly)
and does NOT make any profitability claims or use real market data.
"""

from __future__ import annotations

from datetime import date

from nifty_research.analytics.metrics import compute_metrics
from nifty_research.analytics.reporter import write_run_report
from nifty_research.backtest.engine import BacktestEngine
from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    load_base_config,
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.metadata_db import MetadataDB
from nifty_research.data.synthetic import generate_synthetic_monthly_dataset


def main() -> None:
    base_cfg = load_base_config("config/base.yaml")
    strategy_cfg = load_strategy_config("config/strategy_ic_45dte.yaml")
    costs_cfg = load_execution_costs_config("config/execution_costs.yaml")
    specs_cfg = load_market_specs_config("config/market_specs.yaml")
    calendar = MarketCalendar(specs_cfg)

    df = generate_synthetic_monthly_dataset(
        calendar,
        start_date=date(2024, 1, 1),
        end_date=date(2025, 12, 31),
        seed=42,
    )
    engine = BacktestEngine(
        strategy_cfg=strategy_cfg,
        costs_cfg=costs_cfg,
        market_specs_cfg=specs_cfg,
    )
    result = engine.run(
        df,
        run_id="demo_ic_45dte_v1_strict",
        data_source="synthetic_fixture_seed42",
        notes="Synthetic smoke test under strict v1 0.5% expiry-risk rule (not market data).",
        enforce_coverage_gate=False,  # Synthetic fixture uses 2 bars/day (10:00 & 15:15), not 1-min
    )
    result.manifest.metrics_json = compute_metrics(result)

    with MetadataDB(
        base_cfg.paths.metadata_db,
        memory_limit=base_cfg.duckdb.memory_limit,
        threads=base_cfg.duckdb.threads,
    ) as db:
        db.save_run(result.manifest, result.trades, result.skips)

    report_dir = write_run_report(result, base_cfg.paths.reports_dir)
    m = result.manifest.metrics_json
    print(f"Demo run saved to: {report_dir}")
    print(f"Trades executed: {m['total_trades']} | Signals skipped: {m['total_skips']}")
    print(f"Skip reasons: {m['skip_reason_counts']}")


if __name__ == "__main__":
    main()
