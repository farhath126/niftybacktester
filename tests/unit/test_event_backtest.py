from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from nifty_research.backtest.event_engine import EventBacktestResult, EventDrivenICBacktester
from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    apply_dotted_override,
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.enums import ExitReason, OptionType, SkipReason, SlippageMode
from nifty_research.pricing.black76 import black76_price, spot_to_forward


def _build_bar_rows(
    *,
    ts: datetime,
    expiry: date,
    spot: float,
    price_scale: float = 1.0,
    open_scale: float | None = None,
    high_scale: float | None = None,
    low_scale: float | None = None,
    drop_strike: float | None = None,
    base_tte_days: int = 45,
) -> list[dict]:
    tte = max(base_tte_days / 365.0, 1.0 / 365.0)
    fwd = spot_to_forward(spot, tte, 0.068, 0.012)
    rows = []
    for k in range(21800, 26501, 50):
        if drop_strike is not None and float(k) == drop_strike:
            continue
        for opt in (OptionType.CE, OptionType.PE):
            base_px = max(1.0, black76_price(fwd, float(k), tte, 0.14, 0.068, opt))
            c = round(base_px * price_scale, 4)
            o = round(base_px * (open_scale if open_scale is not None else price_scale), 4)
            h = round(base_px * (high_scale if high_scale is not None else max(o / base_px, c / base_px)), 4)
            l = round(max(0.05, base_px * (low_scale if low_scale is not None else min(o / base_px, c / base_px))), 4)
            rows.append(
                {
                    "timestamp": ts,
                    "trade_date": ts.date(),
                    "expiry_date": expiry,
                    "strike": float(k),
                    "option_type": opt.value,
                    "open": o,
                    "high": max(h, o, c),
                    "low": min(l, o, c),
                    "close": c,
                    "volume": 1000.0,
                    "oi": 5000.0,
                    "spot": spot,
                }
            )
    return rows


def _make_engine(
    *,
    relax_risk_for_exit_test: bool = False,
    trigger_basis: str = "synchronized_close",
    apply_slippage: bool = False,
) -> EventDrivenICBacktester:
    specs = load_market_specs_config("config/market_specs.yaml")
    costs = load_execution_costs_config("config/execution_costs.yaml")
    strat = load_strategy_config("config/strategy_ic_45dte.yaml")
    if relax_risk_for_exit_test:
        strat = apply_dotted_override(strat, {"portfolio.max_expiry_risk_pct": 0.05})
    return EventDrivenICBacktester(
        strategy_cfg=strat,
        costs_cfg=costs,
        market_specs_cfg=specs,
        trigger_basis=trigger_basis,
        apply_slippage=apply_slippage,
    )


def test_next_bar_open_entry_and_exact_cashflow_accounting() -> None:
    """Signal fires at t (10:00 close=1.0x). Entry MUST fill at t+1 (10:01 OPEN=1.10x), NOT t close!"""
    exp = date(2025, 7, 31)
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    entry_day = cal.select_entry_date(exp, 45, "nearest_trading_day")
    t_sig = datetime.combine(entry_day, datetime.strptime("10:00", "%H:%M").time())
    t_fill = t_sig + timedelta(minutes=1)
    t_exit = datetime(2025, 7, 1, 10, 0)  # Profit target bar

    rows = []
    rows += _build_bar_rows(ts=t_sig, expiry=exp, spot=24000.0, price_scale=1.00)
    rows += _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0, open_scale=1.10, price_scale=1.05)
    rows += _build_bar_rows(ts=t_exit, expiry=exp, spot=24000.0, price_scale=0.40)

    res: EventBacktestResult = _make_engine(relax_risk_for_exit_test=True).run(pd.DataFrame(rows))
    assert len(res.trades) == 1
    tr = res.trades[0]

    # Entry timestamp MUST be t+1 (10:01), strictly AFTER signal timestamp (10:00)
    assert tr.signal_timestamp == t_sig
    assert tr.entry_timestamp == t_fill
    assert tr.exit_reason == ExitReason.PROFIT_TARGET
    assert tr.lot_size == 75  # Actual historical lot size in June 2025 (NOT today's 65!)

    # Exact 4-leg cashflow reconciliation
    assert len(tr.legs) == 4
    sum_leg_gross = sum(l.gross_pnl_inr for l in tr.legs)
    sum_leg_net = sum(l.net_pnl_inr for l in tr.legs)
    assert sum_leg_gross == pytest.approx(tr.gross_pnl_inr, abs=0.05)
    assert sum_leg_net == pytest.approx(tr.net_pnl_inr, abs=0.05)
    assert (tr.entry_cashflow_net_inr + tr.exit_cashflow_net_inr) == pytest.approx(tr.net_pnl_inr, abs=0.05)
    assert (res.final_cash_inr - res.initial_capital_inr) == pytest.approx(tr.net_pnl_inr, abs=0.05)
    assert tr.mfe_inr > 0


def test_same_bar_tp_and_sl_conflict_resolves_adversely_to_stop_loss() -> None:
    exp = date(2025, 7, 31)
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    entry_day = cal.select_entry_date(exp, 45, "nearest_trading_day")
    t_sig = datetime.combine(entry_day, datetime.strptime("10:00", "%H:%M").time())
    t_fill = t_sig + timedelta(minutes=1)
    t_wild = datetime(2025, 7, 1, 10, 0)

    rows = []
    rows += _build_bar_rows(ts=t_sig, expiry=exp, spot=24000.0, price_scale=1.0)
    rows += _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0, open_scale=1.0, price_scale=1.0)
    # Wild candle: high=3.0x (touches 2x SL!) AND low=0.2x (touches 0.5x TP!) simultaneously
    rows += _build_bar_rows(ts=t_wild, expiry=exp, spot=24000.0, open_scale=1.0, high_scale=3.0, low_scale=0.2, price_scale=1.2)

    # Under explicit ohlc_extremes mode -> adverse STOP_LOSS conflict resolution
    res = _make_engine(relax_risk_for_exit_test=True, trigger_basis="ohlc_extremes").run(pd.DataFrame(rows))
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.exit_reason == ExitReason.STOP_LOSS
    assert tr.same_bar_tp_sl_conflict is True
    assert tr.mae_inr < 0
    assert tr.mfe_inr > 0

    # Under default safe synchronized_close mode -> NO phantom trigger from non-simultaneous highs/lows!
    res_safe = _make_engine(relax_risk_for_exit_test=True, trigger_basis="synchronized_close").run(pd.DataFrame(rows))
    assert len(res_safe.trades) == 0


def test_zero_volume_bars_blocked_on_entry_and_leg_log_populated() -> None:
    exp = date(2025, 7, 31)
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    entry_day = cal.select_entry_date(exp, 45, "nearest_trading_day")
    t_sig = datetime.combine(entry_day, datetime.strptime("10:00", "%H:%M").time())
    t_fill = t_sig + timedelta(minutes=1)
    t_exit = datetime(2025, 7, 1, 10, 0)

    # 1) Zero volume on next bar -> entry MUST be skipped
    r_sig = _build_bar_rows(ts=t_sig, expiry=exp, spot=24000.0)
    r_fill_zv = _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0)
    for r in r_fill_zv:
        r["volume"] = 0.0
    res_zv = _make_engine(relax_risk_for_exit_test=True).run(pd.DataFrame(r_sig + r_fill_zv))
    assert len(res_zv.trades) == 0
    assert any(s.reason == "ZERO_VOLUME_NEXT_BAR_FILL" for s in res_zv.skips)

    # 2) Valid fill & exit -> leg-level audit fields populated cleanly
    r_fill_ok = _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0)
    r_exit_ok = _build_bar_rows(ts=t_exit, expiry=exp, spot=24000.0, price_scale=0.40)
    res_ok = _make_engine(relax_risk_for_exit_test=True, apply_slippage=True).run(
        pd.DataFrame(r_sig + r_fill_ok + r_exit_ok)
    )
    assert len(res_ok.trades) == 1
    assert res_ok.trades[0].total_slippage_inr > 0
    lg0 = res_ok.trades[0].legs[0]
    assert lg0.quantity == res_ok.trades[0].lots * res_ok.trades[0].lot_size
    assert res_ok.trades[0].lot_size == 75
    assert lg0.signal_date == t_sig.date()
    assert lg0.signal_price is not None and lg0.signal_price > 0
    assert lg0.entry_volume == 1000.0
    assert lg0.exit_trigger_date == t_exit.date()
    assert lg0.exit_volume == 1000.0


def test_time_exit_21_dte_and_expiry_settlement() -> None:
    exp = date(2025, 7, 31)
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    entry_day = cal.select_entry_date(exp, 45, "nearest_trading_day")
    t_sig = datetime.combine(entry_day, datetime.strptime("10:00", "%H:%M").time())
    t_fill = t_sig + timedelta(minutes=1)
    t_21 = datetime(2025, 7, 10, 10, 0)  # exactly 21 calendar DTE

    rows = []
    rows += _build_bar_rows(ts=t_sig, expiry=exp, spot=24000.0, price_scale=1.0)
    rows += _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0, open_scale=1.0, price_scale=1.0)
    rows += _build_bar_rows(ts=t_21, expiry=exp, spot=24000.0, price_scale=0.90)

    res_te = _make_engine(relax_risk_for_exit_test=True).run(pd.DataFrame(rows))
    assert len(res_te.trades) == 1
    assert res_te.trades[0].exit_reason == ExitReason.TIME_EXIT
    assert res_te.trades[0].exit_calendar_dte == 21


def test_strict_v1_risk_budget_and_historical_lot_size_skips() -> None:
    """Under exact v1 ₹15L / 0.5% = ₹7,500 budget, historical 75-unit lot trade is skipped."""
    exp = date(2025, 7, 31)
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    entry_day = cal.select_entry_date(exp, 45, "nearest_trading_day")
    t_sig = datetime.combine(entry_day, datetime.strptime("10:00", "%H:%M").time())
    t_fill = t_sig + timedelta(minutes=1)

    rows = _build_bar_rows(ts=t_sig, expiry=exp, spot=24000.0) + _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0)
    res = _make_engine(relax_risk_for_exit_test=False).run(pd.DataFrame(rows))
    assert len(res.trades) == 0
    assert len(res.skips) == 1
    assert res.skips[0].reason == SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT.value
    assert res.skips[0].lot_size == 75
    assert res.skips[0].risk_budget_inr == pytest.approx(7500.0)
    assert res.final_cash_inr == pytest.approx(1_500_000.0)


def test_missing_leg_on_next_bar_cancels_order_no_invented_fill() -> None:
    exp = date(2025, 7, 31)
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    entry_day = cal.select_entry_date(exp, 45, "nearest_trading_day")
    t_sig = datetime.combine(entry_day, datetime.strptime("10:00", "%H:%M").time())
    t_fill = t_sig + timedelta(minutes=1)

    # First find which long_ce strike signal selects
    rows_sig = _build_bar_rows(ts=t_sig, expiry=exp, spot=24000.0)
    eng = _make_engine(relax_risk_for_exit_test=True)
    audit = eng.constructor.construct(pd.DataFrame(rows_sig), entry_timestamp=t_sig, expiry_date=exp)
    assert audit.eligible and audit.long_ce_strike is not None

    # Drop that exact long_ce wing on t+1 -> MUST NOT invent a fill!
    rows_fill = _build_bar_rows(ts=t_fill, expiry=exp, spot=24000.0, drop_strike=audit.long_ce_strike)
    res = eng.run(pd.DataFrame(rows_sig + rows_fill))
    assert len(res.trades) == 0
    assert any(s.reason == "MISSING_NEXT_BAR_FILL" for s in res.skips)
