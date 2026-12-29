from datetime import date

import pytest

from nifty_research.core.config import (
    PortfolioConfig,
    load_execution_costs_config,
)
from nifty_research.core.enums import RiskBasis, Side, SkipReason
from nifty_research.execution.costs import TransactionCostModel
from nifty_research.portfolio.sizing import PositionSizer


def test_effective_dated_stt_schedules() -> None:
    model = TransactionCostModel(load_execution_costs_config("config/execution_costs.yaml"))
    # Sell 100 qty @ ₹100 = ₹10,000 turnover
    c_2024_may = model.compute_leg_cost(trade_date=date(2024, 5, 10), side=Side.SELL, fill_price=100.0, quantity=100)
    c_2025_jan = model.compute_leg_cost(trade_date=date(2025, 1, 10), side=Side.SELL, fill_price=100.0, quantity=100)
    c_2026_jun = model.compute_leg_cost(trade_date=date(2026, 6, 10), side=Side.SELL, fill_price=100.0, quantity=100)
    assert c_2024_may.stt == pytest.approx(6.25, abs=1e-3)   # 0.0625%
    assert c_2025_jan.stt == pytest.approx(10.0, abs=1e-3)   # 0.10%
    assert c_2026_jun.stt == pytest.approx(15.0, abs=1e-3)   # 0.15%

    # Buy side pays stamp duty, zero STT
    c_buy = model.compute_leg_cost(trade_date=date(2026, 6, 10), side=Side.BUY, fill_price=100.0, quantity=100)
    assert c_buy.stt == 0.0
    assert c_buy.stamp_duty == pytest.approx(0.30, abs=1e-3)
    assert c_buy.brokerage == 20.0
    assert c_buy.gst > 0

    # Expiry ITM exercise STT (no brokerage)
    c_ex = model.compute_leg_cost(
        trade_date=date(2026, 6, 10),
        side=Side.SELL,
        fill_price=200.0,
        quantity=65,
        is_exercise_settlement=True,
        intrinsic_value_per_unit=200.0,
    )
    assert c_ex.brokerage == 0.0
    assert c_ex.stt == pytest.approx(200.0 * 65 * 0.0015, abs=1e-3)


@pytest.mark.parametrize("lot_size", [25, 50, 65, 75])
def test_strict_v1_risk_budget_skips_one_lot_for_500_wing(lot_size: int) -> None:
    cfg = PortfolioConfig(
        initial_capital=1_500_000.0,
        max_expiry_risk_pct=0.005,
        risk_basis=RiskBasis.EXPIRY_WING_LOSS,
        skip_if_one_lot_exceeds_budget=True,
    )
    sizer = PositionSizer(cfg)
    decision = sizer.size_iron_condor(
        available_equity_inr=1_500_000.0,
        available_margin_inr=1_500_000.0,
        lot_size=lot_size,
        max_wing_width_points=500.0,
        initial_net_credit_points=80.0,
        stop_loss_credit_multiple=2.0,
    )
    assert not decision.approved
    assert decision.lots == 0
    assert decision.skip_reason == SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT
    assert decision.risk_budget_inr == pytest.approx(7500.0)
    assert decision.risk_per_lot_inr == pytest.approx(420.0 * lot_size)


def test_stop_loss_risk_basis_can_size_when_explicitly_configured() -> None:
    cfg = PortfolioConfig(
        initial_capital=1_500_000.0,
        max_expiry_risk_pct=0.005,  # ₹7,500
        risk_basis=RiskBasis.STOP_LOSS_RISK,
        skip_if_one_lot_exceeds_budget=True,
    )
    sizer = PositionSizer(cfg)
    decision = sizer.size_iron_condor(
        available_equity_inr=1_500_000.0,
        available_margin_inr=1_500_000.0,
        lot_size=65,
        max_wing_width_points=500.0,
        initial_net_credit_points=80.0,
        stop_loss_credit_multiple=2.0,
    )
    # 1 lot SL risk = 80 * 65 = ₹5,200 <= ₹7,500 -> 1 lot approved
    assert decision.approved
    assert decision.lots == 1
    assert decision.planned_risk_inr == pytest.approx(5200.0)
