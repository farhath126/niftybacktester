from datetime import date, datetime
from pathlib import Path

import pandas as pd

from nifty_research.analytics.metrics import compute_metrics
from nifty_research.analytics.reporter import write_run_report
from nifty_research.backtest.engine import BacktestEngine
from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    apply_dotted_override,
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.enums import ExitReason, OptionType, SkipReason, SlippageMode
from nifty_research.core.metadata_db import MetadataDB
from nifty_research.data.synthetic import generate_synthetic_monthly_dataset
from nifty_research.research.optimizer import build_walk_forward_splits


def _build_two_bar_scenario(
    *,
    entry_short_px: float,
    entry_long_px: float,
    exit_short_px: float,
    exit_long_px: float,
    exit_date: date,
) -> pd.DataFrame:
    exp = date(2025, 7, 31)
    entry_dt = datetime(2025, 6, 16, 10, 0)  # 45 calendar DTE
    exit_dt = datetime(exit_date.year, exit_date.month, exit_date.day, 15, 15)
    # Use a wide symmetric set of strikes priced around entry spot so delta selection works cleanly
    rows = []
    spot = 24000.0
    strikes = list(range(22000, 26001, 50))
    from nifty_research.pricing.black76 import black76_price, spot_to_forward

    fwd_entry = spot_to_forward(spot, 45 / 365.0, 0.068, 0.012)
    for k in strikes:
        for opt in (OptionType.CE, OptionType.PE):
            px_e = max(0.5, black76_price(fwd_entry, float(k), 45 / 365.0, 0.14, 0.068, opt))
            rows.append(
                {
                    "timestamp": entry_dt,
                    "trade_date": entry_dt.date(),
                    "expiry_date": exp,
                    "strike": float(k),
                    "option_type": opt.value,
                    "open": px_e,
                    "high": px_e,
                    "low": px_e,
                    "close": px_e,
                    "volume": 1000.0,
                    "oi": 5000.0,
                    "spot": spot,
                    "vendor_iv": 0.14,
                    "source_relative_strike": "SYN",
                    "calendar_dte": 45,
                    "quality_flags": "",
                }
            )
            # Set uniform exit scaling by adjusting option close relative to entry
            ratio = exit_short_px / max(entry_short_px, 0.01)
            px_x = max(0.05, px_e * ratio)
            if exit_long_px != entry_long_px and abs(k - spot) > 1000:
                px_x = max(0.05, px_e * (exit_long_px / max(entry_long_px, 0.01)))
            rows.append(
                {
                    "timestamp": exit_dt,
                    "trade_date": exit_date,
                    "expiry_date": exp,
                    "strike": float(k),
                    "option_type": opt.value,
                    "open": px_x,
                    "high": px_x,
                    "low": px_x,
                    "close": px_x,
                    "volume": 1000.0,
                    "oi": 5000.0,
                    "spot": spot,
                    "vendor_iv": 0.14,
                    "source_relative_strike": "SYN",
                    "calendar_dte": (exp - exit_date).days,
                    "quality_flags": "",
                }
            )
    return pd.DataFrame(rows)


def test_strict_v1_backtest_logs_skips_and_writes_report(tmp_path: Path) -> None:
    specs = load_market_specs_config("config/market_specs.yaml")
    costs = load_execution_costs_config("config/execution_costs.yaml")
    strat = load_strategy_config("config/strategy_ic_45dte.yaml")
    cal = MarketCalendar(specs)

    df = generate_synthetic_monthly_dataset(
        cal, start_date=date(2025, 1, 1), end_date=date(2025, 6, 30), seed=7
    )
    engine = BacktestEngine(strategy_cfg=strat, costs_cfg=costs, market_specs_cfg=specs)
    res = engine.run(df, run_id="test_strict_v1", data_source="synthetic", enforce_coverage_gate=False)
    res.manifest.metrics_json = compute_metrics(res)

    assert len(res.trades) == 0
    assert len(res.skips) >= 1
    assert any(s.reason == SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT for s in res.skips)

    with MetadataDB(tmp_path / "meta.duckdb") as db:
        db.save_run(res.manifest, res.trades, res.skips)
        assert len(db.list_runs()) == 1
        assert len(db.load_skips("test_strict_v1")) == len(res.skips)

    report_dir = write_run_report(res, tmp_path / "reports")
    assert (report_dir / "summary.md").exists()
    assert (report_dir / "manifest.json").exists()
    assert (report_dir / "skips.csv").exists()


def test_profit_target_stop_loss_and_time_exit_triggers() -> None:
    specs = load_market_specs_config("config/market_specs.yaml")
    costs = load_execution_costs_config("config/execution_costs.yaml")
    costs.slippage.mode = SlippageMode.ZERO

    base_strat = load_strategy_config("config/strategy_ic_45dte.yaml")
    relaxed = apply_dotted_override(
        base_strat,
        {"portfolio.max_expiry_risk_pct": 0.05},  # Relax ONLY in unit test to exercise exits
    )
    engine = BacktestEngine(strategy_cfg=relaxed, costs_cfg=costs, market_specs_cfg=specs)

    # 1) Profit target (cost-to-close drops to 40% of entry <= 50%)
    df_tp = _build_two_bar_scenario(
        entry_short_px=100, entry_long_px=100, exit_short_px=40, exit_long_px=40, exit_date=date(2025, 7, 1)
    )
    res_tp = engine.run(df_tp, enforce_coverage_gate=False)
    assert len(res_tp.trades) == 1
    assert res_tp.trades[0].exit_reason == ExitReason.PROFIT_TARGET
    assert res_tp.trades[0].net_pnl_inr > 0

    # 2) Stop loss with gap-through (cost-to-close jumps to 2.8x entry >= 2.0x; fills at 2.8x, NOT clamped!)
    df_sl = _build_two_bar_scenario(
        entry_short_px=100, entry_long_px=100, exit_short_px=280, exit_long_px=280, exit_date=date(2025, 7, 1)
    )
    res_sl = engine.run(df_sl, enforce_coverage_gate=False)
    assert len(res_sl.trades) == 1
    assert res_sl.trades[0].exit_reason == ExitReason.STOP_LOSS
    assert res_sl.trades[0].net_pnl_inr < 0
    assert res_sl.trades[0].exit_cost_to_close_points > 2.5 * res_sl.trades[0].initial_net_credit_points

    # 3) Time exit at 21 calendar DTE (2025-07-31 - 21 days = 2025-07-10)
    df_te = _build_two_bar_scenario(
        entry_short_px=100, entry_long_px=100, exit_short_px=90, exit_long_px=90, exit_date=date(2025, 7, 10)
    )
    res_te = engine.run(df_te, enforce_coverage_gate=False)
    assert len(res_te.trades) == 1
    assert res_te.trades[0].exit_reason == ExitReason.TIME_EXIT


def test_walk_forward_splits_do_not_overlap() -> None:
    splits = build_walk_forward_splits(
        start_date=date(2021, 1, 1),
        end_date=date(2025, 12, 31),
        mode="expanding",
        train_months=24,
        test_months=12,
        step_months=12,
    )
    assert len(splits) == 3
    for s in splits:
        assert s.train_end < s.test_start
