"""Comprehensive portfolio-level performance analytics & 11-artifact reporting bundle.

Never hides losing periods, unrecovered drawdowns, rejected entries, skipped signals,
or incomplete data.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px


def _max_streaks(pnl_series: list[float]) -> tuple[int, int]:
    max_wins = max_losses = cur_w = cur_l = 0
    for pnl in pnl_series:
        if pnl > 0:
            cur_w += 1
            cur_l = 0
            max_wins = max(max_wins, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_losses = max(max_losses, cur_l)
    return max_wins, max_losses


def _drawdown_stats(eq_df: pd.DataFrame) -> dict[str, Any]:
    if eq_df.empty:
        return {
            "max_drawdown_inr": 0.0,
            "max_drawdown_pct": 0.0,
            "max_drawdown_duration_days": 0,
            "max_recovery_time_days": 0,
            "currently_underwater": False,
        }
    work = eq_df.sort_values("date").reset_index(drop=True)
    work["peak"] = work["equity"].cummax()
    work["dd_inr"] = work["equity"] - work["peak"]
    work["dd_pct"] = np.where(work["peak"] > 0, work["dd_inr"] / work["peak"] * 100.0, 0.0)

    max_dd_inr = float(work["dd_inr"].min())
    max_dd_pct = float(work["dd_pct"].min())

    # Compute drawdown durations & recovery times across every peak-to-peak underwater spell
    peak_date = work["date"].iloc[0]
    in_dd = False
    dd_start: date | None = None
    max_dd_dur = 0
    max_recovery_days: int | None = 0
    underwater_at_end = False

    for row in work.itertuples(index=False):
        if row.dd_inr < -1e-6:
            if not in_dd:
                in_dd = True
                dd_start = peak_date
            dur = (row.date - dd_start).days if dd_start else 0
            max_dd_dur = max(max_dd_dur, dur)
        else:
            if in_dd and dd_start is not None:
                rec_days = (row.date - dd_start).days
                max_recovery_days = max(max_recovery_days or 0, rec_days)
                in_dd = False
                dd_start = None
            peak_date = row.date

    if in_dd:
        underwater_at_end = True
        max_recovery_days = None  # Explicitly NOT hidden as 0 when still unrecovered!

    return {
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "max_drawdown_duration_days": int(max_dd_dur),
        "max_recovery_time_days": max_recovery_days,
        "currently_underwater": underwater_at_end,
    }


def _iv_regime(iv: float | None) -> str:
    if iv is None or (isinstance(iv, float) and math.isnan(iv)):
        return "UNKNOWN"
    v = iv / 100.0 if iv > 3.0 else iv
    if v < 0.13:
        return "LOW (<13%)"
    if v <= 0.17:
        return "MID (13-17%)"
    return "HIGH (>17%)"


def _holding_bucket(days: float) -> str:
    if days <= 7:
        return "0-7d"
    if days <= 14:
        return "8-14d"
    if days <= 21:
        return "15-21d"
    return "22d+"


def _group_perf(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return pd.DataFrame(columns=[col, "trades", "win_rate_pct", "gross_pnl_inr", "total_costs_inr", "net_pnl_inr", "avg_net_pnl_inr"])
    rows = []
    for k, grp in df.groupby(col, dropna=False, sort=True):
        n = len(grp)
        wins = int((grp["net_pnl_inr"] > 0).sum())
        rows.append(
            {
                col: str(k),
                "trades": n,
                "win_rate_pct": round(wins / n * 100.0, 2),
                "gross_pnl_inr": round(float(grp["gross_pnl_inr"].sum()), 2),
                "total_costs_inr": round(float(grp["total_costs_inr"].sum()), 2),
                "net_pnl_inr": round(float(grp["net_pnl_inr"].sum()), 2),
                "avg_net_pnl_inr": round(float(grp["net_pnl_inr"].mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def compute_and_export_portfolio_analytics(
    *,
    initial_capital_inr: float,
    trades_df: pd.DataFrame,
    skips_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    output_dir: str | Path,
    has_reliable_margin: bool = False,
) -> dict[str, Any]:
    """Compute all portfolio metrics & write all 11 analytics artifacts + unified audit dataset."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Normalize daily equity series
    if not equity_df.empty:
        eq = equity_df.copy()
        eq["date"] = pd.to_datetime(eq["trade_date"]).dt.date
        daily_eq = eq.groupby("date", sort=True)["equity_inr"].last().reset_index()
        daily_eq.columns = ["date", "equity"]
        daily_eq["peak"] = daily_eq["equity"].cummax()
        daily_eq["drawdown_inr"] = daily_eq["equity"] - daily_eq["peak"]
        daily_eq["drawdown_pct"] = np.where(daily_eq["peak"] > 0, daily_eq["drawdown_inr"] / daily_eq["peak"] * 100.0, 0.0)
        ending_cap = float(daily_eq["equity"].iloc[-1])
        days_span = max(1, (daily_eq["date"].iloc[-1] - daily_eq["date"].iloc[0]).days)
    else:
        daily_eq = pd.DataFrame(columns=["date", "equity", "peak", "drawdown_inr", "drawdown_pct"])
        ending_cap = initial_capital_inr
        days_span = 1

    dd_stats = _drawdown_stats(daily_eq[["date", "equity"]] if not daily_eq.empty else pd.DataFrame())

    # Trade-level metrics
    tdf = trades_df.copy() if not trades_df.empty else pd.DataFrame()
    if not tdf.empty:
        tdf["exit_date_dt"] = pd.to_datetime(tdf["exit_date"])
        tdf["exit_year"] = tdf["exit_date_dt"].dt.year
        tdf["exit_month"] = tdf["exit_date_dt"].dt.month
        gross_pnl = float(tdf["gross_pnl_inr"].sum())
        total_charges = float(tdf["total_costs_inr"].sum())
        total_slip = float(tdf["total_slippage_inr"].sum()) if "total_slippage_inr" in tdf.columns else 0.0
        net_pnl = float(tdf["net_pnl_inr"].sum())
        n_trades = len(tdf)
        wins = tdf.loc[tdf["net_pnl_inr"] > 0, "net_pnl_inr"]
        losses = tdf.loc[tdf["net_pnl_inr"] <= 0, "net_pnl_inr"]
        win_rate = len(wins) / n_trades * 100.0
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = float(losses.mean()) if not losses.empty else 0.0
        gross_wins = float(wins.sum()) if not wins.empty else 0.0
        gross_losses_abs = abs(float(losses.sum())) if not losses.empty else 0.0
        profit_factor = (gross_wins / gross_losses_abs) if gross_losses_abs > 1e-9 else (None if gross_wins > 0 else 0.0)
        expectancy = net_pnl / n_trades
        largest_win = float(tdf["net_pnl_inr"].max())
        largest_loss = float(tdf["net_pnl_inr"].min())
        max_cw, max_cl = _max_streaks(tdf["net_pnl_inr"].tolist())
        total_risk = float(tdf["planned_expiry_risk_inr"].sum()) if "planned_expiry_risk_inr" in tdf.columns else 0.0
        ret_on_max_risk = (net_pnl / total_risk * 100.0) if total_risk > 0 else None
        if has_reliable_margin and "estimated_margin_inr" in tdf.columns and float(tdf["estimated_margin_inr"].sum()) > 0:
            ret_on_margin = net_pnl / float(tdf["estimated_margin_inr"].sum()) * 100.0
        else:
            ret_on_margin = None
    else:
        gross_pnl = total_charges = total_slip = net_pnl = 0.0
        n_trades = 0
        win_rate = avg_win = avg_loss = expectancy = largest_win = largest_loss = 0.0
        profit_factor = 0.0
        max_cw = max_cl = 0
        ret_on_max_risk = None
        ret_on_margin = None

    return_pct = (ending_cap - initial_capital_inr) / initial_capital_inr * 100.0 if initial_capital_inr > 0 else 0.0
    years = max(days_span / 365.25, 1.0 / 365.25)
    cagr_pct = ((ending_cap / initial_capital_inr) ** (1.0 / years) - 1.0) * 100.0 if ending_cap > 0 and initial_capital_inr > 0 else -100.0

    # 1) Equity curve & 2) Drawdown curve
    daily_eq.to_csv(out / "equity_curve.csv", index=False)
    daily_eq.to_csv(out / "drawdown_curve.csv", index=False)
    if not daily_eq.empty:
        px.line(daily_eq, x="date", y="equity", title="Portfolio Equity Curve (₹)").write_html(out / "equity_curve.html")
        px.area(daily_eq, x="date", y="drawdown_pct", title="Drawdown Curve (%)").write_html(out / "drawdown_curve.html")

    # 3) Monthly P&L heatmap + 11) Rolling 3M / 6M returns
    if not daily_eq.empty:
        deq = daily_eq.copy()
        deq["dt"] = pd.to_datetime(deq["date"])
        monthly_end = deq.set_index("dt")["equity"].resample("ME").last().dropna()
        monthly_ret_pct = monthly_end.pct_change() * 100.0
        if len(monthly_end) >= 1 and initial_capital_inr > 0:
            monthly_ret_pct.iloc[0] = (monthly_end.iloc[0] / initial_capital_inr - 1.0) * 100.0
        roll_df = pd.DataFrame(
            {
                "month_end": monthly_end.index.date,
                "equity_inr": monthly_end.values,
                "monthly_return_pct": np.round(monthly_ret_pct.values, 4),
                "rolling_3m_return_pct": np.round(((monthly_end / monthly_end.shift(3)) - 1.0).values * 100.0, 4),
                "rolling_6m_return_pct": np.round(((monthly_end / monthly_end.shift(6)) - 1.0).values * 100.0, 4),
            }
        )
        roll_df.to_csv(out / "rolling_3m_6m_returns.csv", index=False)
        px.line(
            roll_df, x="month_end", y=["rolling_3m_return_pct", "rolling_6m_return_pct"],
            title="Rolling 3-Month & 6-Month Returns (%)",
        ).write_html(out / "rolling_3m_6m_returns.html")
        monthly_returns_list = [
            {"month_end": str(r.month_end), "monthly_return_pct": float(r.monthly_return_pct)}
            for r in roll_df.itertuples(index=False)
        ]
    else:
        roll_df = pd.DataFrame()
        monthly_returns_list = []

    if not tdf.empty:
        heatmap = tdf.pivot_table(
            index="exit_year", columns="exit_month", values="net_pnl_inr", aggfunc="sum", fill_value=0.0
        )
        heatmap.to_csv(out / "monthly_pnl_heatmap.csv")
        px.imshow(
            heatmap, text_auto=".0f", aspect="auto",
            labels={"x": "Month", "y": "Year", "color": "Net PnL (₹)"},
            title="Monthly Realized P&L Heatmap (₹)",
        ).write_html(out / "monthly_pnl_heatmap.html")

        # 4) Yearly performance table
        yearly = _group_perf(tdf, "exit_year").rename(columns={"exit_year": "year"})
        yearly["return_on_initial_cap_pct"] = (yearly["net_pnl_inr"] / initial_capital_inr * 100.0).round(4)
        yearly.to_csv(out / "yearly_performance.csv", index=False)
        annual_returns_list = yearly.to_dict(orient="records")

        # 5) Distribution of trade returns
        px.histogram(tdf, x="net_pnl_inr", nbins=20, title="Distribution of Trade Net P&L (₹)").write_html(
            out / "trade_return_distribution.html"
        )

        # 6) Winning vs losing trade analysis
        win_loss = {
            "total_trades": n_trades,
            "winners": int((tdf["net_pnl_inr"] > 0).sum()),
            "losers": int((tdf["net_pnl_inr"] <= 0).sum()),
            "win_rate_pct": round(win_rate, 2),
            "avg_winner_inr": round(avg_win, 2),
            "avg_loser_inr": round(avg_loss, 2),
            "largest_winner_inr": round(largest_win, 2),
            "largest_loser_inr": round(largest_loss, 2),
            "max_consecutive_wins": max_cw,
            "max_consecutive_losses": max_cl,
            "payoff_ratio": round(abs(avg_win / avg_loss), 4) if avg_loss < 0 else None,
        }
        (out / "win_loss_analysis.json").write_text(json.dumps(win_loss, indent=2), encoding="utf-8")

        # 7) Performance by entry IV regime
        tdf["iv_regime"] = tdf["short_ce_iv"].map(_iv_regime) if "short_ce_iv" in tdf.columns else "UNKNOWN"
        _group_perf(tdf, "iv_regime").to_csv(out / "perf_by_iv_regime.csv", index=False)

        # 8) Performance by entry delta (rounded bucket)
        if "short_ce_delta" in tdf.columns:
            tdf["delta_bucket"] = tdf["short_ce_delta"].apply(
                lambda x: f"{round(abs(float(x)) * 20) / 20:.2f}" if pd.notna(x) else "UNKNOWN"
            )
        else:
            tdf["delta_bucket"] = "UNKNOWN"
        _group_perf(tdf, "delta_bucket").to_csv(out / "perf_by_entry_delta.csv", index=False)

        # 9) Performance by wing width
        if "wing_width_points" not in tdf.columns and {"long_ce_strike", "short_ce_strike"}.issubset(tdf.columns):
            tdf["wing_width_points"] = (tdf["long_ce_strike"] - tdf["short_ce_strike"]).round(0)
        _group_perf(tdf, "wing_width_points").to_csv(out / "perf_by_wing_width.csv", index=False)

        # 10) Performance by holding period
        tdf["holding_bucket"] = tdf["holding_calendar_days"].map(_holding_bucket)
        _group_perf(tdf, "holding_bucket").to_csv(out / "perf_by_holding_period.csv", index=False)
    else:
        win_loss = {"total_trades": 0, "winners": 0, "losers": 0}
        annual_returns_list = []
        pd.DataFrame().to_csv(out / "monthly_pnl_heatmap.csv", index=False)
        pd.DataFrame().to_csv(out / "yearly_performance.csv", index=False)
        (out / "win_loss_analysis.json").write_text(json.dumps(win_loss, indent=2), encoding="utf-8")
        for fn in ("perf_by_iv_regime.csv", "perf_by_entry_delta.csv", "perf_by_wing_width.csv", "perf_by_holding_period.csv"):
            pd.DataFrame().to_csv(out / fn, index=False)

    # Unified audit dataset: ALL executed trades + rejected entries + skipped signals
    audit_rows: list[dict[str, Any]] = []
    if not tdf.empty:
        for r in tdf.itertuples(index=False):
            audit_rows.append(
                {
                    "record_type": "EXECUTED_TRADE",
                    "timestamp": str(r.entry_timestamp),
                    "expiry_date": str(r.expiry_date),
                    "status_or_reason": str(r.exit_reason),
                    "net_pnl_inr": float(r.net_pnl_inr),
                    "gross_pnl_inr": float(r.gross_pnl_inr),
                    "total_costs_inr": float(r.total_costs_inr),
                    "detail": f"lots={getattr(r, 'lots', 1)}, lot_size={getattr(r, 'lot_size', '')}",
                }
            )
    if skips_df is not None and not skips_df.empty:
        for r in skips_df.itertuples(index=False):
            audit_rows.append(
                {
                    "record_type": "SKIPPED_OR_REJECTED",
                    "timestamp": str(getattr(r, "timestamp", "")),
                    "expiry_date": str(getattr(r, "expiry_date", "")),
                    "status_or_reason": str(getattr(r, "reason", "")),
                    "net_pnl_inr": 0.0,
                    "gross_pnl_inr": 0.0,
                    "total_costs_inr": 0.0,
                    "detail": str(getattr(r, "detail", "")),
                }
            )
    pd.DataFrame(audit_rows).to_csv(out / "full_audit_dataset.csv", index=False)

    summary: dict[str, Any] = {
        "starting_capital_inr": round(initial_capital_inr, 2),
        "ending_capital_inr": round(ending_cap, 2),
        "gross_pnl_inr": round(gross_pnl, 2),
        "total_charges_inr": round(total_charges, 2),
        "total_slippage_inr": round(total_slip, 2),
        "net_pnl_inr": round(net_pnl, 2),
        "return_pct": round(return_pct, 4),
        "cagr_pct": round(cagr_pct, 4),
        **dd_stats,
        "total_trades": n_trades,
        "total_skips_and_rejections": int(len(skips_df)) if skips_df is not None else 0,
        "win_rate_pct": round(win_rate, 2),
        "avg_winner_inr": round(avg_win, 2),
        "avg_loser_inr": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 4) if profit_factor is not None else None,
        "expectancy_inr": round(expectancy, 2),
        "largest_winning_trade_inr": round(largest_win, 2),
        "largest_losing_trade_inr": round(largest_loss, 2),
        "max_consecutive_wins": max_cw,
        "max_consecutive_losses": max_cl,
        "return_on_max_risk_pct": round(ret_on_max_risk, 4) if ret_on_max_risk is not None else None,
        "return_on_margin_pct": round(ret_on_margin, 4) if ret_on_margin is not None else None,
        "margin_note": "reliable_historical_margin_used" if has_reliable_margin else "margin_unavailable_not_estimated",
        "monthly_returns": monthly_returns_list,
        "annual_returns": annual_returns_list,
    }
    (out / "portfolio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
