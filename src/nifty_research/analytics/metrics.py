from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from nifty_research.core.models import BacktestResult


def compute_metrics(result: BacktestResult) -> dict[str, Any]:
    """Compute neutral, descriptive backtest statistics (no profitability guarantees)."""
    init_cap = result.manifest.initial_capital_inr
    trades = result.trades
    skips = result.skips
    eq_curve = result.equity_curve

    skip_counts = dict(Counter(s.reason.value for s in skips))
    exit_counts = dict(Counter(t.exit_reason.value for t in trades))

    if eq_curve:
        final_eq = eq_curve[-1].equity_inr
        max_dd_inr = min(p.drawdown_inr for p in eq_curve)
        max_dd_pct = min(p.drawdown_pct for p in eq_curve)
        # Daily equity series for Sharpe/Sortino
        eq_df = pd.DataFrame([{"date": p.trade_date, "equity": p.equity_inr} for p in eq_curve])
        daily_eq = eq_df.groupby("date", sort=True)["equity"].last()
        daily_rets = daily_eq.pct_change().dropna()
        n_days = max(1, (daily_eq.index[-1] - daily_eq.index[0]).days) if len(daily_eq) > 1 else 1
        years = max(n_days / 365.25, 1.0 / 365.25)
        cagr_pct = ((final_eq / init_cap) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 and init_cap > 0 else -100.0

        std = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
        mean_r = float(daily_rets.mean()) if len(daily_rets) > 0 else 0.0
        sharpe = (mean_r / std * math.sqrt(252.0)) if std > 1e-12 else 0.0
        downside = daily_rets[daily_rets < 0]
        down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        sortino = (mean_r / down_std * math.sqrt(252.0)) if down_std > 1e-12 else 0.0
    else:
        final_eq = init_cap
        max_dd_inr = 0.0
        max_dd_pct = 0.0
        cagr_pct = 0.0
        sharpe = 0.0
        sortino = 0.0

    total_net_pnl = sum(t.net_pnl_inr for t in trades)
    total_gross_pnl = sum(t.gross_pnl_inr for t in trades)
    total_costs = sum(t.total_costs_inr for t in trades)
    total_slip = sum(t.total_slippage_inr for t in trades)
    total_return_pct = (total_net_pnl / init_cap * 100.0) if init_cap > 0 else 0.0

    n_trades = len(trades)
    if n_trades > 0:
        wins = [t.net_pnl_inr for t in trades if t.net_pnl_inr > 0]
        losses = [t.net_pnl_inr for t in trades if t.net_pnl_inr <= 0]
        win_rate_pct = len(wins) / n_trades * 100.0
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        gross_wins = sum(wins)
        gross_losses_abs = abs(sum(losses))
        profit_factor = (gross_wins / gross_losses_abs) if gross_losses_abs > 1e-9 else (math.inf if gross_wins > 0 else 0.0)
        expectancy = total_net_pnl / n_trades
        avg_hold_days = float(np.mean([t.holding_calendar_days for t in trades]))
        avg_credit_captured = float(np.mean([t.credit_captured_pct for t in trades]))
    else:
        win_rate_pct = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        profit_factor = 0.0
        expectancy = 0.0
        avg_hold_days = 0.0
        avg_credit_captured = 0.0

    calmar_like = (cagr_pct / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-9 else 0.0
    pf_json = None if math.isinf(profit_factor) else round(profit_factor, 4)

    return {
        "initial_capital_inr": round(init_cap, 2),
        "final_equity_inr": round(final_eq, 2),
        "total_gross_pnl_inr": round(total_gross_pnl, 2),
        "total_costs_inr": round(total_costs, 2),
        "total_slippage_inr": round(total_slip, 2),
        "total_net_pnl_inr": round(total_net_pnl, 2),
        "total_return_pct": round(total_return_pct, 4),
        "cagr_pct": round(cagr_pct, 4),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "calmar_like_score": round(calmar_like, 4),
        "total_trades": n_trades,
        "total_skips": len(skips),
        "win_rate_pct": round(win_rate_pct, 2),
        "avg_win_inr": round(avg_win, 2),
        "avg_loss_inr": round(avg_loss, 2),
        "profit_factor": pf_json,
        "expectancy_inr": round(expectancy, 2),
        "avg_holding_days": round(avg_hold_days, 2),
        "avg_credit_captured_pct": round(avg_credit_captured, 2),
        "exit_reason_counts": exit_counts,
        "skip_reason_counts": skip_counts,
    }
