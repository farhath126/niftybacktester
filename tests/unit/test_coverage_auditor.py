from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd
import pytest

from nifty_research.backtest.engine import BacktestEngine
from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.enums import OptionType
from nifty_research.data.coverage_auditor import (
    AuditThresholds,
    DataCoverageAuditor,
    DataCoverageGateError,
    solve_strike_for_delta,
)
from nifty_research.pricing.black76 import black76_price, spot_to_forward


def _build_1min_cycle_df(
    *,
    expiry: date,
    entry_date: date,
    spot: float = 24000.0,
    iv: float = 0.14,
    half_width_points: int = 2200,
    include_minutes: list[time] | None = None,
    drop_strike: float | None = None,
) -> pd.DataFrame:
    minutes = include_minutes or [time(10, m) for m in range(5)]
    tte = (expiry - entry_date).days / 365.0
    r = 0.068
    fwd = spot_to_forward(spot, tte, r, 0.012)
    rows = []
    for t in minutes:
        ts = datetime.combine(entry_date, t)
        for k in range(int(spot - half_width_points), int(spot + half_width_points) + 1, 50):
            if drop_strike is not None and float(k) == drop_strike:
                continue
            for opt in (OptionType.CE, OptionType.PE):
                px = max(0.5, black76_price(fwd, float(k), tte, iv, r, opt))
                rows.append(
                    {
                        "timestamp": ts,
                        "trade_date": entry_date,
                        "expiry_date": expiry,
                        "strike": float(k),
                        "option_type": opt.value,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "volume": 1000.0,
                        "oi": 5000.0,
                        "iv": iv,
                        "spot": spot,
                    }
                )
    return pd.DataFrame(rows)


def test_auditor_flags_atm_plus_10_insufficient_and_backtester_refuses() -> None:
    specs = load_market_specs_config("config/market_specs.yaml")
    costs = load_execution_costs_config("config/execution_costs.yaml")
    strat = load_strategy_config("config/strategy_ic_45dte.yaml")
    cal = MarketCalendar(specs)

    exp = date(2025, 7, 31)
    entry_dt = cal.select_entry_date(exp, 45, "nearest_trading_day")
    # Mimics DhanHQ ATM±10 ceiling (±500 pts)
    df_narrow = _build_1min_cycle_df(expiry=exp, entry_date=entry_dt, half_width_points=500)

    auditor = DataCoverageAuditor(
        calendar=cal,
        strategy_cfg=strat,
        thresholds=AuditThresholds(
            min_all_four_legs_complete_pct=80.0,
            session_open=time(10, 0),
            session_close=time(10, 4),
        ),
    )
    rep = auditor.audit(df_narrow, expiries=[exp])
    assert rep.verdict == "FAIL_INSUFFICIENT_COVERAGE"
    assert rep.outside_atm_10_cycles_count == 1
    assert rep.all_four_legs_entry_count == 0
    assert rep.max_strike_distance_from_atm_steps is not None
    assert rep.max_strike_distance_from_atm_steps > 10
    assert len(rep.recommendations) >= 1

    # Backtester MUST refuse to run when coverage gate fails!
    engine = BacktestEngine(strategy_cfg=strat, costs_cfg=costs, market_specs_cfg=specs)
    with pytest.raises(DataCoverageGateError, match="FAIL_INSUFFICIENT_COVERAGE"):
        engine.run(
            df_narrow,
            enforce_coverage_gate=True,
            coverage_thresholds=AuditThresholds(
                min_all_four_legs_complete_pct=80.0,
                session_open=time(10, 0),
                session_close=time(10, 4),
            ),
        )


def test_auditor_passes_full_chain_and_detects_missing_wing_without_substitution() -> None:
    specs = load_market_specs_config("config/market_specs.yaml")
    strat = load_strategy_config("config/strategy_ic_45dte.yaml")
    cal = MarketCalendar(specs)

    exp = date(2025, 7, 31)
    entry_dt = cal.select_entry_date(exp, 45, "nearest_trading_day")
    th = AuditThresholds(
        min_all_four_legs_complete_pct=80.0,
        session_open=time(10, 0),
        session_close=time(10, 4),
    )
    # Full chain covering +/- 2200 pts
    df_full = _build_1min_cycle_df(expiry=exp, entry_date=entry_dt, half_width_points=2200)
    auditor = DataCoverageAuditor(calendar=cal, strategy_cfg=strat, thresholds=th)
    rep_ok = auditor.audit(df_full, expiries=[exp])
    assert rep_ok.verdict == "PASS"
    assert rep_ok.all_four_legs_entry_pct == 100.0
    assert rep_ok.all_four_legs_complete_pct == 100.0
    assert rep_ok.cycles[0].sync_ratio_pct == 100.0
    assert rep_ok.cycles[0].any_leg_outside_atm_10 is True  # Still truthfully reports > ATM±10!

    # Now drop exact long CE wing -> auditor MUST NOT substitute adjacent strike!
    long_ce_k = rep_ok.cycles[0].long_ce_strike
    assert long_ce_k is not None
    df_missing_wing = _build_1min_cycle_df(
        expiry=exp, entry_date=entry_dt, half_width_points=2200, drop_strike=long_ce_k
    )
    rep_miss = auditor.audit(df_missing_wing, expiries=[exp])
    assert rep_miss.verdict == "FAIL_INSUFFICIENT_COVERAGE"
    assert rep_miss.all_four_legs_entry_count == 0
    assert rep_miss.cycles[0].missing_phase == "BOTH"
    long_ce_leg = [l for l in rep_miss.cycles[0].legs if l.leg_name == "long_ce"][0]
    assert long_ce_leg.missing_at_entry is True
    assert long_ce_leg.missing_bars == 5


def test_solve_strike_for_delta_is_monotone_and_symmetric() -> None:
    f, t, sigma, r = 24600.0, 45 / 365.0, 0.14, 0.068
    c20 = solve_strike_for_delta(
        forward=f, time_to_expiry_years=t, sigma=sigma, risk_free_rate=r,
        target_delta=0.20, option_type=OptionType.CE,
    )
    c30 = solve_strike_for_delta(
        forward=f, time_to_expiry_years=t, sigma=sigma, risk_free_rate=r,
        target_delta=0.30, option_type=OptionType.CE,
    )
    p20 = solve_strike_for_delta(
        forward=f, time_to_expiry_years=t, sigma=sigma, risk_free_rate=r,
        target_delta=-0.20, option_type=OptionType.PE,
    )
    assert c20 > c30 > f > p20
