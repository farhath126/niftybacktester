"""CLI to run the mandatory pre-backtest data coverage auditor for NIFTY 45-DTE Iron Condor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config, load_strategy_config
from nifty_research.data.coverage_auditor import AuditThresholds, DataCoverageAuditor


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit fixed-contract 1-min data coverage for NIFTY 45-DTE Iron Condor"
    )
    parser.add_argument(
        "--input",
        default="data/processed/fixed_contracts/fixed_contracts.parquet",
        help="Path to reconstructed fixed_contracts.parquet",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/coverage_audit",
        help="Directory for data_coverage_audit.md and .json",
    )
    parser.add_argument("--strategy", default="config/strategy_ic_45dte.yaml")
    parser.add_argument("--specs", default="config/market_specs.yaml")
    parser.add_argument("--min-coverage-pct", type=float, default=80.0)
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: Input dataset not found: {in_path}", file=sys.stderr)
        return 2

    df = pd.read_parquet(in_path)
    calendar = MarketCalendar(load_market_specs_config(args.specs))
    strategy_cfg = load_strategy_config(args.strategy)
    auditor = DataCoverageAuditor(
        calendar=calendar,
        strategy_cfg=strategy_cfg,
        thresholds=AuditThresholds(min_all_four_legs_complete_pct=args.min_coverage_pct),
    )
    report = auditor.audit(df)
    out_dir = auditor.write_report(report, args.output_dir)
    print(f"Audit report written to: {out_dir}")
    print((out_dir / "data_coverage_audit.md").read_text(encoding="utf-8"))
    return 0 if report.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
