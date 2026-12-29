"""Run the v1 NIFTY 45-DTE Iron Condor backtest on reconstructed Parquet data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nifty_research.analytics.metrics import compute_metrics
from nifty_research.analytics.reporter import write_run_report
from nifty_research.backtest.engine import BacktestEngine
from nifty_research.core.config import (
    load_base_config,
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.metadata_db import MetadataDB


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NIFTY 45-DTE IC backtest from Parquet")
    parser.add_argument("--strategy", default="config/strategy_ic_45dte.yaml")
    parser.add_argument("--costs", default="config/execution_costs.yaml")
    parser.add_argument("--specs", default="config/market_specs.yaml")
    parser.add_argument("--base", default="config/base.yaml")
    parser.add_argument("--data-dir", default=None, help="Override reconstructed Parquet directory")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    base_cfg = load_base_config(args.base)
    strategy_cfg = load_strategy_config(args.strategy)
    costs_cfg = load_execution_costs_config(args.costs)
    specs_cfg = load_market_specs_config(args.specs)

    data_dir = Path(args.data_dir or base_cfg.paths.reconstructed_dir)
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No Parquet files found under {data_dir}. Download/normalize data first or run scripts/run_demo_backtest.py."
        )
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    engine = BacktestEngine(
        strategy_cfg=strategy_cfg,
        costs_cfg=costs_cfg,
        market_specs_cfg=specs_cfg,
    )
    result = engine.run(df, run_id=args.run_id, data_source=str(data_dir))
    metrics = compute_metrics(result)
    result.manifest.metrics_json = metrics

    with MetadataDB(
        base_cfg.paths.metadata_db,
        memory_limit=base_cfg.duckdb.memory_limit,
        threads=base_cfg.duckdb.threads,
    ) as db:
        db.save_run(result.manifest, result.trades, result.skips)

    report_dir = write_run_report(result, base_cfg.paths.reports_dir)
    print(f"Run ID: {result.manifest.run_id}")
    print(f"Report written to: {report_dir}")
    print(f"Trades: {metrics['total_trades']} | Skips: {metrics['total_skips']} | Net PnL (₹): {metrics['total_net_pnl_inr']:,.2f}")


if __name__ == "__main__":
    main()
