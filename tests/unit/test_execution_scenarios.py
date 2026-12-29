from datetime import date

import pytest

from nifty_research.core.config import load_execution_costs_config
from nifty_research.core.enums import Side
from nifty_research.execution.scenarios import (
    HardenedExecutionModel,
    load_execution_scenarios,
    price_trade_under_scenario,
)


def test_historical_stt_rates_by_effective_date() -> None:
    costs = load_execution_costs_config("config/execution_costs.yaml")
    sc = load_execution_scenarios("config/execution_scenarios.yaml")["base"]
    m = HardenedExecutionModel(costs_cfg=costs, scenario=sc, scenario_name="base")

    # Zero-volume settlement isn't used here; inspect STT component directly for fixed turnover
    f_2022 = m.cost_engine.compute_leg_cost(trade_date=date(2022, 6, 15), side=Side.SELL, fill_price=100.0, quantity=100)
    f_2024 = m.cost_engine.compute_leg_cost(trade_date=date(2024, 6, 15), side=Side.SELL, fill_price=100.0, quantity=100)
    f_2025 = m.cost_engine.compute_leg_cost(trade_date=date(2025, 6, 15), side=Side.SELL, fill_price=100.0, quantity=100)
    f_2026 = m.cost_engine.compute_leg_cost(trade_date=date(2026, 6, 15), side=Side.SELL, fill_price=100.0, quantity=100)
    assert f_2022.stt == pytest.approx(5.0, abs=1e-3)     # 0.05%
    assert f_2024.stt == pytest.approx(6.25, abs=1e-3)    # 0.0625%
    assert f_2025.stt == pytest.approx(10.0, abs=1e-3)    # 0.10%
    assert f_2026.stt == pytest.approx(15.0, abs=1e-3)    # 0.15%


def test_scenario_ordering_and_per_leg_wing_slippage() -> None:
    costs = load_execution_costs_config("config/execution_costs.yaml")
    scenarios = load_execution_scenarios("config/execution_scenarios.yaml")

    trade_legs = [
        {"leg_name": "short_ce", "opening_side": "SELL", "option_type": "CE", "strike": 25800.0, "entry_reference_price": 80.0, "exit_reference_price": 30.0, "entry_volume": 5000.0, "exit_volume": 5000.0},
        {"leg_name": "long_ce",  "opening_side": "BUY",  "option_type": "CE", "strike": 26300.0, "entry_reference_price": 18.0, "exit_reference_price": 6.0,  "entry_volume": 1000.0, "exit_volume": 1000.0},
        {"leg_name": "short_pe", "opening_side": "SELL", "option_type": "PE", "strike": 23800.0, "entry_reference_price": 90.0, "exit_reference_price": 35.0, "entry_volume": 5000.0, "exit_volume": 5000.0},
        {"leg_name": "long_pe",  "opening_side": "BUY",  "option_type": "PE", "strike": 23300.0, "entry_reference_price": 22.0, "exit_reference_price": 8.0,  "entry_volume": 1000.0, "exit_volume": 1000.0},
    ]

    results = {}
    for name in ("optimistic", "base", "stress"):
        m = HardenedExecutionModel(costs_cfg=costs, scenario=scenarios[name], scenario_name=name)
        results[name] = price_trade_under_scenario(
            trade_legs=trade_legs,
            entry_date=date(2025, 6, 16),
            exit_date=date(2025, 7, 1),
            lot_size=75,
            lots=1,
            exit_reason="STOP_LOSS",
            model=m,
        )

    assert results["optimistic"]["execution_data_basis"] == "ohlc_spread_proxy"
    assert results["optimistic"]["spread_slip_impact_inr"] < results["base"]["spread_slip_impact_inr"] < results["stress"]["spread_slip_impact_inr"]
    assert results["stress"]["net_pnl_inr"] <= results["base"]["net_pnl_inr"] <= results["optimistic"]["net_pnl_inr"]

    # Per-leg wing multiplier: long_ce (same ref px) pays more slip than short_ce in base scenario
    bm = HardenedExecutionModel(costs_cfg=costs, scenario=scenarios["base"], scenario_name="base")
    s_fill = bm.fill_leg(leg_name="short_ce", side=Side.SELL, trade_date=date(2025, 6, 16), quantity=75, reference_price=50.0)
    l_fill = bm.fill_leg(leg_name="long_ce", side=Side.BUY, trade_date=date(2025, 6, 16), quantity=75, reference_price=50.0)
    assert l_fill.slippage_points > s_fill.slippage_points


def test_real_bid_ask_quote_mode_vs_ohlc_proxy_and_market_impact() -> None:
    costs = load_execution_costs_config("config/execution_costs.yaml")
    sc = load_execution_scenarios("config/execution_scenarios.yaml")["base"]
    m = HardenedExecutionModel(costs_cfg=costs, scenario=sc, scenario_name="base")

    q_fill = m.fill_leg(
        leg_name="short_ce", side=Side.SELL, trade_date=date(2025, 6, 16),
        quantity=75, reference_price=100.0, bid=99.0, ask=101.0,
    )
    assert q_fill.execution_data_basis == "bid_ask_quote"
    assert q_fill.fill_price < 99.0  # Starts from bid, plus explicit slip

    low_vol = m.fill_leg(
        leg_name="short_ce", side=Side.BUY, trade_date=date(2025, 6, 16),
        quantity=750, reference_price=100.0, bar_volume=1000.0,
    )
    high_vol = m.fill_leg(
        leg_name="short_ce", side=Side.BUY, trade_date=date(2025, 6, 16),
        quantity=750, reference_price=100.0, bar_volume=100000.0,
    )
    assert low_vol.market_impact_points > high_vol.market_impact_points
