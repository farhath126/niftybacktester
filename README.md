# NIFTY Options Research & Backtesting System

Research-only quantitative backtesting framework for NIFTY 50 monthly index options using Python, Parquet, DuckDB, and the DhanHQ v2 Historical Data API.

> **Important:** This repository contains **no live trading / order placement functionality** and makes **no profitability claims**.

## Architecture

- `src/nifty_research/core/` — Typed Pydantic v2 models, YAML config loader, effective-dated NSE calendar/lot-size specs, DuckDB metadata & experiment tracker.
- `src/nifty_research/data/` — DhanHQ v2 rolling options client, rate-limited resumable downloader, immutable raw JSON storage, normalization/validation, fixed-contract reconstruction from rolling `ATM±N` snapshots.
- `src/nifty_research/pricing/` — Black-76 pricing, put-call parity forward estimator, implied volatility solver, Greeks, and delta-based strike selection.
- `src/nifty_research/execution/` — Slippage models, effective-dated Indian options transaction cost engine (brokerage, STT, NSE txn, stamp duty, SEBI, GST, IPFT), and fill simulator.
- `src/nifty_research/portfolio/` — Position sizing, expiry-risk budget enforcement, margin guardrails, and skip-reason audit tracking.
- `src/nifty_research/strategy/` — Strategy interface and `IronCondor45DTE` v1 (no adjustments, no rolling, no re-entries).
- `src/nifty_research/backtest/` — Event-driven backtest engine, position lifecycle, and reproducible `RunManifest` / audit log emitter.
- `src/nifty_research/analytics/` — Performance, drawdown, expectancy, exit-reason, and skip-reason analytics plus report exporters.
- `src/nifty_research/research/` — Parameter sweep grid runner and expanding/rolling walk-forward tester.
- `src/nifty_research/ui/` — Read-only Streamlit interactive research dashboard.

## Strategy v1 Defaults (`config/strategy_ic_45dte.yaml`)

- Underlying: `NIFTY`, monthly expiry (`MONTH`), target entry `~45` calendar DTE.
- Short CE: `+0.20` delta; Short PE: `-0.20` delta.
- Wings: `Long CE = Short CE + 500`, `Long PE = Short PE - 500`.
- Profit target: `50%` of initial net credit.
- Stop loss: exit when cost to close reaches `2×` initial net credit.
- Time exit: `21` calendar DTE.
- Capital: `₹15,00,000`; max planned expiry risk per position: `0.5%` (`₹7,500`). Skip trade if 1 lot exceeds risk budget.

> **Sizing Feasibility Note:** With 500-point wings and NIFTY lot sizes of 25–75 units, `₹7,500` expiry risk requires 200–400 points of net credit for a single lot, so v1 will explicitly skip trades that violate the rule and log the exact reason in `skip_events`.

> **DhanHQ API Coverage Note:** Verify strike offset limits (`ATM±10` near / `ATM±3` non-near documented by DhanHQ) with `scripts/verify_dhan.py` before running multi-year downloads for 45-DTE wide wings.

## Quickstart (MacBook Air M1 / Python 3.12)

```bash
source .venv/bin/activate
cp .env.example .env  # add DHAN_CLIENT_ID & DHAN_ACCESS_TOKEN for data downloads

# 1. Verify DhanHQ rolling options API access & actual strike coverage
python scripts/verify_dhan.py --date 2025-06-10

# 2. Run automated tests (uses synthetic fixtures, no API credentials needed)
pytest

# 3. Run a reproducible demo backtest on synthetic monthly option chains
python scripts/run_demo_backtest.py

# 4. Launch the interactive research dashboard
streamlit run src/nifty_research/ui/dashboard.py
```

## Disclaimer

For quantitative research and historical simulation only. Past or simulated results do not imply future performance.
