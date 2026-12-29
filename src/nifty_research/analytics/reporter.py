from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nifty_research.core.models import BacktestResult


def write_run_report(result: BacktestResult, reports_dir: str | Path) -> Path:
    """Write reproducible report bundle: manifest, metrics, trades, skips, equity curve, audit log, summary.md."""
    run_dir = Path(reports_dir) / result.manifest.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "manifest.json").write_text(
        result.manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(result.manifest.metrics_json, indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "audit_events.jsonl").write_text(
        "\n".join(json.dumps(e, sort_keys=True) for e in result.audit_events) + ("\n" if result.audit_events else ""),
        encoding="utf-8",
    )

    trades_df = pd.DataFrame([t.model_dump(mode="json") for t in result.trades])
    skips_df = pd.DataFrame([s.model_dump(mode="json") for s in result.skips])
    eq_df = pd.DataFrame([e.model_dump(mode="json") for e in result.equity_curve])

    trades_df.to_csv(run_dir / "trades.csv", index=False)
    skips_df.to_csv(run_dir / "skips.csv", index=False)
    eq_df.to_csv(run_dir / "equity_curve.csv", index=False)

    m = result.manifest.metrics_json
    lines = [
        f"# Backtest Report: `{result.manifest.run_id}`",
        "",
        "> **Research Output Only:** Historical or synthetic simulation. No profitability claims.",
        "",
        "## Metadata",
        f"- **Strategy:** `{result.manifest.strategy_name}` v`{result.manifest.strategy_version}`",
        f"- **Config hash:** `{result.manifest.config_hash}`",
        f"- **Data source:** `{result.manifest.data_source}`",
        f"- **Date range:** `{result.manifest.data_start_date}` to `{result.manifest.data_end_date}`",
        f"- **Git SHA:** `{result.manifest.git_sha or 'N/A'}`",
        "",
        "## Summary Statistics",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Initial Capital (₹) | {m.get('initial_capital_inr', 0):,.2f} |",
        f"| Final Equity (₹) | {m.get('final_equity_inr', 0):,.2f} |",
        f"| Gross PnL (₹) | {m.get('total_gross_pnl_inr', 0):,.2f} |",
        f"| Statutory & Brokerage Costs (₹) | {m.get('total_costs_inr', 0):,.2f} |",
        f"| Adverse Slippage (₹) | {m.get('total_slippage_inr', 0):,.2f} |",
        f"| Net PnL (₹) | {m.get('total_net_pnl_inr', 0):,.2f} |",
        f"| Total Return (%) | {m.get('total_return_pct', 0):.2f}% |",
        f"| Max Drawdown (%) | {m.get('max_drawdown_pct', 0):.2f}% |",
        f"| Total Trades | {m.get('total_trades', 0)} |",
        f"| Skipped Signals | {m.get('total_skips', 0)} |",
        f"| Win Rate (%) | {m.get('win_rate_pct', 0):.2f}% |",
        f"| Profit Factor | {m.get('profit_factor', 'N/A')} |",
        f"| Expectancy / Trade (₹) | {m.get('expectancy_inr', 0):,.2f} |",
        f"| Sharpe (daily) | {m.get('sharpe', 0):.2f} |",
        f"| Sortino (daily) | {m.get('sortino', 0):.2f} |",
        "",
        "## Exit Reasons",
    ]
    exit_counts = m.get("exit_reason_counts", {})
    if exit_counts:
        for k, v in sorted(exit_counts.items()):
            lines.append(f"- `{k}`: {v}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("## Skip Reasons")
    skip_counts = m.get("skip_reason_counts", {})
    if skip_counts:
        for k, v in sorted(skip_counts.items()):
            lines.append(f"- `{k}`: {v}")
    else:
        lines.append("- None")

    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir
