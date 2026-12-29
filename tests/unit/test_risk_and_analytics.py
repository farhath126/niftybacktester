from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from nifty_research.analytics.portfolio_analytics import compute_and_export_portfolio_analytics
from nifty_research.portfolio.risk_manager import PortfolioRiskConfig, PortfolioRiskManager


def test_risk_manager_forbids_martingale_averaging_and_overlap() -> None:
    with pytest.raises(ValueError, match="Martingale"):
        PortfolioRiskConfig(allow_martingale=True)
    with pytest.raises(ValueError, match="Averaging down"):
        PortfolioRiskConfig(allow_averaging_down=True)
    with pytest.raises(ValueError, match="Increasing risk after losing"):
        PortfolioRiskConfig(increase_risk_after_loss=True)

    rm = PortfolioRiskManager(PortfolioRiskConfig(initial_capital_inr=1_500_000.0, max_expiry_risk_pct=0.005))
    # Strict 0.5% = ₹7,500 skips 1 lot of 500-pt wing (400 pts * 65 = ₹26,000)
    chk_skip = rm.evaluate_entry(
        timestamp=datetime(2025, 11, 14, 10, 0),
        expiry_date=date(2025, 12, 30),
        current_equity_inr=1_500_000.0,
        open_expiries=[],
        lot_size=65,
        max_wing_width_points=500.0,
        net_credit_points=100.0,
    )
    assert not chk_skip.approved and chk_skip.rejection_reason == "RISK_BUDGET_EXCEEDED_ONE_LOT"

    # Overlapping position blocked
    chk_ov = rm.evaluate_entry(
        timestamp=datetime(2025, 11, 14, 10, 0),
        expiry_date=date(2026, 1, 27),
        current_equity_inr=1_500_000.0,
        open_expiries=[date(2025, 12, 30)],
        lot_size=65,
        max_wing_width_points=500.0,
        net_credit_points=450.0,
    )
    assert not chk_ov.approved and chk_ov.rejection_reason == "OVERLAPPING_POSITION_BLOCKED"

    # Averaging down into same expiry blocked
    chk_ad = rm.evaluate_entry(
        timestamp=datetime(2025, 11, 14, 10, 0),
        expiry_date=date(2025, 12, 30),
        current_equity_inr=1_500_000.0,
        open_expiries=[date(2025, 12, 30)],
        lot_size=65,
        max_wing_width_points=500.0,
        net_credit_points=450.0,
    )
    assert not chk_ad.approved and chk_ad.rejection_reason == "AVERAGING_DOWN_BLOCKED"

    # Risk budget NEVER increases after a losing trade
    rm.record_closed_trade_pnl(-50_000.0)
    chk_after_loss = rm.evaluate_entry(
        timestamp=datetime(2025, 12, 1, 10, 0),
        expiry_date=date(2026, 1, 27),
        current_equity_inr=1_450_000.0,
        open_expiries=[],
        lot_size=65,
        max_wing_width_points=500.0,
        net_credit_points=450.0,
    )
    assert chk_after_loss.risk_budget_inr == pytest.approx(7250.0)


def test_portfolio_analytics_writes_all_11_artifacts_and_unrecovered_dd(tmp_path: Path) -> None:
    trades = pd.DataFrame(
        [
            {"entry_timestamp": "2024-07-15", "expiry_date": "2024-08-29", "exit_date": "2024-08-01", "holding_calendar_days": 17, "gross_pnl_inr": 10000.0, "total_costs_inr": 500.0, "total_slippage_inr": 300.0, "net_pnl_inr": 9500.0, "planned_expiry_risk_inr": 9000.0, "short_ce_iv": 0.12, "short_ce_delta": 0.20, "wing_width_points": 500.0, "exit_reason": "PROFIT_TARGET"},
            {"entry_timestamp": "2024-10-14", "expiry_date": "2024-11-28", "exit_date": "2024-11-01", "holding_calendar_days": 18, "gross_pnl_inr": -15000.0, "total_costs_inr": 600.0, "total_slippage_inr": 500.0, "net_pnl_inr": -15600.0, "planned_expiry_risk_inr": 9500.0, "short_ce_iv": 0.18, "short_ce_delta": 0.20, "wing_width_points": 500.0, "exit_reason": "STOP_LOSS"},
            {"entry_timestamp": "2025-01-13", "expiry_date": "2025-02-27", "exit_date": "2025-02-01", "holding_calendar_days": 19, "gross_pnl_inr": -4000.0, "total_costs_inr": 400.0, "total_slippage_inr": 200.0, "net_pnl_inr": -4400.0, "planned_expiry_risk_inr": 25000.0, "short_ce_iv": 0.15, "short_ce_delta": 0.20, "wing_width_points": 500.0, "exit_reason": "TIME_EXIT"},
        ]
    )
    skips = pd.DataFrame(
        [{"timestamp": "2024-08-12", "expiry_date": "2024-09-26", "reason": "MISSING_LONG_WING", "detail": "CE 26900 absent"}]
    )
    eq = pd.DataFrame(
        [
            {"trade_date": "2024-07-15", "equity_inr": 1_500_000.0},
            {"trade_date": "2024-08-01", "equity_inr": 1_509_500.0},
            {"trade_date": "2024-11-01", "equity_inr": 1_493_900.0},
            {"trade_date": "2025-02-01", "equity_inr": 1_489_500.0},
        ]
    )
    summary = compute_and_export_portfolio_analytics(
        initial_capital_inr=1_500_000.0,
        trades_df=trades,
        skips_df=skips,
        equity_df=eq,
        output_dir=tmp_path,
        has_reliable_margin=False,
    )
    assert summary["total_trades"] == 3
    assert summary["total_skips_and_rejections"] == 1
    assert summary["max_consecutive_wins"] == 1
    assert summary["max_consecutive_losses"] == 2
    assert summary["largest_winning_trade_inr"] == 9500.0
    assert summary["largest_losing_trade_inr"] == -15600.0
    assert summary["currently_underwater"] is True
    assert summary["max_recovery_time_days"] is None  # Unrecovered DD NOT hidden!
    assert summary["return_on_margin_pct"] is None

    expected_files = [
        "equity_curve.csv", "equity_curve.html",
        "drawdown_curve.csv", "drawdown_curve.html",
        "monthly_pnl_heatmap.csv", "monthly_pnl_heatmap.html",
        "yearly_performance.csv", "trade_return_distribution.html",
        "win_loss_analysis.json", "perf_by_iv_regime.csv",
        "perf_by_entry_delta.csv", "perf_by_wing_width.csv",
        "perf_by_holding_period.csv", "rolling_3m_6m_returns.csv",
        "rolling_3m_6m_returns.html", "full_audit_dataset.csv",
        "portfolio_summary.json",
    ]
    for f in expected_files:
        assert (tmp_path / f).exists(), f"Missing artifact: {f}"

    audit = pd.read_csv(tmp_path / "full_audit_dataset.csv")
    assert len(audit) == 4  # 3 executed + 1 skipped
