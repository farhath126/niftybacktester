from __future__ import annotations

import shutil
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots

from nifty_research.backtest.straddle_engine import (
    StraddleBacktestResult,
    StraddleConfig,
    run_straddle_backtest,
)
from nifty_research.core.config import (
    LotSizeSchedule,
    load_base_config,
    load_execution_costs_config,
    load_market_specs_config,
)
from nifty_research.data.dhan_client import DhanRollingOptionsClient
from nifty_research.data.straddle_downloader import (
    LOG_JSONL_PATH,
    STOP_FLAG_PATH,
    IntradayManifestStore,
    build_weekday_chunks,
    is_downloader_pid_alive,
    load_available_intraday_months,
    load_intraday_bars,
    read_progress_snapshot,
    read_recent_logs,
    rebuild_all_parquets,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DOWNLOADER_SCRIPT = REPO_ROOT / "scripts" / "download_straddle_data.py"

st.set_page_config(
    page_title="NIFTY Short Straddle Lab & Dhan Downloader",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _load_configs():
    base = load_base_config(REPO_ROOT / "config" / "base.yaml")
    costs = load_execution_costs_config(REPO_ROOT / "config" / "execution_costs.yaml")
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")
    return base, costs, specs


def _fmt_inr(val: float) -> str:
    sign = "-" if val < 0 else ""
    s = f"{abs(val):,.0f}"
    return f"{sign}₹{s}"


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "—"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m}m"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def _spawn_downloader(
    *,
    start_d: date,
    end_d: date,
    expiry_flag: str,
    max_offset: int,
    order: str,
    rps: float,
    retry_failed: bool = False,
    keep_awake: bool = True,
) -> None:
    cmd = [
        sys.executable,
        str(DOWNLOADER_SCRIPT),
        "--start",
        start_d.isoformat(),
        "--end",
        end_d.isoformat(),
        "--expiry-flag",
        expiry_flag,
        "--expiry-code",
        "1",
        "--max-offset",
        str(max_offset),
        "--order",
        order,
        "--rps",
        str(rps),
    ]
    if retry_failed:
        cmd.append("--retry-failed")
    caff = shutil.which("caffeinate") if keep_awake else None
    if caff:
        # -i prevents idle sleep when screen turns off; -s prevents system sleep on AC power.
        # Automatically exits as soon as the downloader process stops.
        cmd = [caff, "-i", "-s", *cmd]
    LOG_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_fh = LOG_JSONL_PATH.with_name("worker_stdout.log").open("a", encoding="utf-8")
    subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _render_coverage_heatmap(cov_df: pd.DataFrame) -> None:
    if cov_df.empty:
        st.info("No download jobs seeded yet. Choose your date range & strike window above, then click **Start / Resume Download**.")
        return
    years = sorted(cov_df["year"].unique().tolist())
    months = list(range(1, 13))
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    z = np.full((len(years), 12), np.nan)
    text = [["" for _ in range(12)] for _ in range(len(years))]
    for _, r in cov_df.iterrows():
        yi = years.index(int(r["year"]))
        mi = int(r["month"]) - 1
        pct = float(r["pct_done"])
        z[yi, mi] = pct
        fail_tag = f"<br>⚠ {int(r['failed'])} fail" if int(r["failed"]) > 0 else ""
        text[yi][mi] = f"{pct:.0f}%{fail_tag}"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=month_labels,
            y=[str(y) for y in years],
            zmin=0,
            zmax=100,
            colorscale=[
                [0.0, "#2b2f3a"],
                [0.01, "#d97706"],
                [0.5, "#eab308"],
                [0.99, "#22c55e"],
                [1.0, "#15803d"],
            ],
            text=text,
            texttemplate="%{text}",
            hovertemplate="Year %{y} %{x}: %{z:.1f}% done<extra></extra>",
            colorbar=dict(title="% Done"),
        )
    )
    fig.update_layout(
        title="Monthly Download Coverage (Year × Month)",
        height=max(220, 48 * len(years) + 90),
        margin=dict(l=40, r=20, t=45, b=30),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _trades_to_df(res: StraddleBacktestResult) -> pd.DataFrame:
    rows = []
    for t in res.trades:
        rows.append(
            {
                "date": t.trade_date,
                "weekday": t.weekday,
                "strike": int(t.strike),
                "lots": t.lots,
                "lot_size": t.lot_size,
                "qty": t.quantity,
                "entry_time": t.entry_time_ist,
                "entry_spot": t.entry_spot,
                "ce_in": t.ce_entry_price,
                "pe_in": t.pe_entry_price,
                "credit": t.combined_entry_credit,
                "iv_avg": t.entry_iv_avg,
                "ce_out": t.ce_exit_price,
                "ce_exit": f"{t.ce_exit_time_ist} ({t.ce_exit_reason})",
                "pe_out": t.pe_exit_price,
                "pe_exit": f"{t.pe_exit_time_ist} ({t.pe_exit_reason})",
                "exit_reason": t.overall_exit_reason,
                "gross_inr": t.gross_pnl_inr,
                "slip_inr": t.total_slippage_inr,
                "costs_inr": t.total_costs_inr,
                "net_inr": t.net_pnl_inr,
                "mfe_inr": t.mfe_inr,
                "mae_inr": t.mae_inr,
                "gap_pct": t.gap_pct,
                "open_rng_pct": t.opening_range_pct,
                "prev_rng_pct": t.prev_day_range_pct,
                "prem_pct": t.straddle_prem_pct,
                "missing_bars": t.missing_strike_bars,
                "capital_after": t.capital_after_inr,
            }
        )
    return pd.DataFrame(rows)


def _render_backtest_analytics(res: StraddleBacktestResult) -> None:
    s = res.summary
    if s["total_trades"] == 0:
        st.warning(
            f"0 trades executed ({s['skipped_days']} days skipped). "
            "Check your date range, downloaded months, filters, or risk sizing budget."
        )
        if res.skips:
            sk_df = pd.DataFrame([vars(x) for x in res.skips])
            st.dataframe(sk_df["reason"].value_counts().rename_axis("reason").reset_index(name="days"), use_container_width=True)
        return

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Net P&L", _fmt_inr(s["net_pnl_inr"]), f"{s['return_pct']:+.2f}%")
    c2.metric("Gross P&L", _fmt_inr(s["gross_pnl_inr"]))
    c3.metric("Costs + Slip", _fmt_inr(-(s["total_costs_inr"] + s["total_slippage_inr"])), f"Cost ₹{s['total_costs_inr']:,.0f}")
    c4.metric("Win Rate", f"{s['win_rate_pct']:.1f}%", f"{s['total_trades']} trades")
    c5.metric("Profit Factor", f"{s['profit_factor']:.2f}", f"Exp ₹{s['expectancy_inr']:,.0f}")
    c6.metric("Max Drawdown", _fmt_inr(s["max_drawdown_inr"]), f"{s['max_drawdown_pct']:.2f}%")

    # Equity & Drawdown
    eq = res.equity_curve.copy()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
    fig.add_trace(
        go.Scatter(x=eq["trade_date"], y=eq["equity_inr"], mode="lines", name="Equity (₹)", line=dict(color="#16a34a", width=2)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=eq["trade_date"], y=eq["drawdown_inr"], mode="lines", fill="tozeroy", name="Drawdown (₹)", line=dict(color="#dc2626", width=1.5)),
        row=2, col=1,
    )
    fig.update_layout(title="Equity Curve & Drawdown", height=440, margin=dict(l=45, r=20, t=45, b=25), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    tdf = _trades_to_df(res)
    tdf["year"] = pd.to_datetime(tdf["date"]).dt.year
    tdf["month"] = pd.to_datetime(tdf["date"]).dt.month

    col_a, col_b = st.columns(2)
    with col_a:
        wday_order = ["Mon", "Tue", "Wed", "Thu", "Fri"]
        wgrp = (
            tdf.groupby("weekday")["net_inr"]
            .agg(["count", "sum", "mean", lambda x: (x > 0).mean() * 100])
            .reindex([w for w in wday_order if w in tdf["weekday"].unique()])
        )
        wgrp.columns = ["trades", "net_pnl", "avg_pnl", "win_pct"]
        fig_w = px.bar(
            wgrp.reset_index(),
            x="weekday",
            y="net_pnl",
            color="net_pnl",
            color_continuous_scale=["#dc2626", "#f59e0b", "#16a34a"],
            title="Net P&L by Weekday",
            text_auto=".0f",
        )
        fig_w.update_layout(height=300, coloraxis_showscale=False, margin=dict(l=30, r=20, t=40, b=25))
        st.plotly_chart(fig_w, use_container_width=True)

    with col_b:
        lgrp = (
            tdf.groupby("lot_size")["net_inr"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        lgrp["lot_size"] = lgrp["lot_size"].astype(str) + " qty"
        fig_l = px.bar(
            lgrp,
            x="lot_size",
            y="sum",
            color="sum",
            color_continuous_scale=["#dc2626", "#f59e0b", "#16a34a"],
            title="Net P&L by Lot Size / Quantity Regime",
            text_auto=".0f",
        )
        fig_l.update_layout(height=300, coloraxis_showscale=False, margin=dict(l=30, r=20, t=40, b=25))
        st.plotly_chart(fig_l, use_container_width=True)

    # Monthly P&L Heatmap
    piv = tdf.pivot_table(index="year", columns="month", values="net_inr", aggfunc="sum")
    for m in range(1, 13):
        if m not in piv.columns:
            piv[m] = np.nan
    piv = piv[list(range(1, 13))].sort_index()
    fig_m = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            y=[str(y) for y in piv.index],
            colorscale="RdYlGn",
            zmid=0,
            text=np.where(np.isnan(piv.values), "", np.round(piv.values, 0).astype(str)),
            texttemplate="%{text}",
            hovertemplate="%{y} %{x}: ₹%{z:,.0f}<extra></extra>",
        )
    )
    fig_m.update_layout(title="Monthly Net P&L (₹)", height=max(200, 50 * len(piv.index) + 80), margin=dict(l=40, r=20, t=40, b=25))
    st.plotly_chart(fig_m, use_container_width=True)

    # Year-wise Profit After December Chart & Year-End Summary Table
    y_rows = []
    cum_profit = 0.0
    for yr in sorted(tdf["year"].unique().tolist()):
        ysub = tdf[tdf["year"] == yr]
        y_net = float(ysub["net_inr"].sum())
        cum_profit += y_net
        m_pnl = ysub.groupby("month")["net_inr"].sum()
        green_m = int((m_pnl > 0).sum())
        tot_m = int(len(m_pnl))
        y_rows.append(
            {
                "year": f"Dec {yr}",
                "trades": int(len(ysub)),
                "year_net_inr": round(y_net, 0),
                "cum_profit_inr": round(cum_profit, 0),
                "ending_cap_inr": round(res.config.initial_capital_inr + cum_profit, 0),
                "green_months": f"{green_m}/{tot_m}",
                "win_pct": round(float((ysub["net_inr"] > 0).mean() * 100.0), 1),
                "avg_lots": round(float(ysub["lots"].mean()), 1),
                "max_lots": int(ysub["lots"].max()),
            }
        )
    ydf = pd.DataFrame(y_rows)
    fig_y = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = ["#16a34a" if v > 0 else "#dc2626" for v in ydf["year_net_inr"]]
    fig_y.add_trace(
        go.Bar(
            x=ydf["year"],
            y=ydf["year_net_inr"],
            name="Year Net P&L (₹)",
            marker_color=bar_colors,
            text=[_fmt_inr(v) for v in ydf["year_net_inr"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig_y.add_trace(
        go.Scatter(
            x=ydf["year"],
            y=ydf["cum_profit_inr"],
            name="Cumulative Profit After Dec (₹)",
            mode="lines+markers",
            line=dict(color="#2563eb", width=2.5),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig_y.update_layout(
        title="Year-Wise Profit & Cumulative Profit After Each December",
        height=380,
        margin=dict(l=45, r=45, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_y.update_yaxes(title_text="Annual Net P&L (₹)", secondary_y=False)
    fig_y.update_yaxes(title_text="Cumulative Profit (₹)", secondary_y=True)
    st.plotly_chart(fig_y, use_container_width=True)
    st.dataframe(ydf, use_container_width=True, hide_index=True)

    # Exit reasons summary
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("**By Exit Reason**")
        ex_tbl = tdf.groupby("exit_reason")["net_inr"].agg(["count", "sum", "mean"]).round(0).sort_values("count", ascending=False)
        st.dataframe(ex_tbl, use_container_width=True)
    with col_d:
        st.markdown("**Skip Summary**")
        if res.skips:
            sk_df = pd.DataFrame([vars(x) for x in res.skips])
            st.dataframe(sk_df["reason"].value_counts().rename_axis("reason").reset_index(name="days"), use_container_width=True)
        else:
            st.info("No days skipped.")

    # Coverage warning if any trade had missing fixed-strike bars
    miss_trades = int((tdf["missing_bars"] > 0).sum())
    if miss_trades > 0:
        st.warning(
            f"⚠ {miss_trades} / {len(tdf)} trades had at least 1 minute where the fixed sold ATM strike "
            "drifted outside the downloaded ATM±offset window (no fake prices invented — download wider ATM±offset for complete coverage)."
        )


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    base_cfg, costs_cfg, specs_cfg = _load_configs()

    st.title("📉 NIFTY Intraday Short Straddle Lab & DhanHQ Downloader")
    st.caption(
        "Research-only · Real DhanHQ 1-min expired options (verified from Aug 2020) · "
        "Strict causal execution · No live trading · No profitability claims"
    )

    # ---------------- SIDEBAR: PRESETS, STRATEGY, FILTERS, SIZING ----------------
    PRESETS = {
        "Custom": None,
        "Min-DD 0DTE · KEEP 30% · No TP (Lowest DD)": dict(
            w_entry_time="09:20", w_exit_time="15:25", w_sl_mode="per_leg_pct",
            w_leg_sl=30, w_on_single="keep_other_active", w_target_mode="none",
            w_dte_filter="0DTE only (Expiry Day)", w_use_min_iv=False, w_min_iv=18.0,
        ),
        "Min-DD 0DTE · TRAIL 35% · No TP (7/7 Green Yrs)": dict(
            w_entry_time="09:20", w_exit_time="15:25", w_sl_mode="per_leg_pct",
            w_leg_sl=35, w_on_single="keep_other_trail_to_cost", w_target_mode="none",
            w_dte_filter="0DTE only (Expiry Day)", w_use_min_iv=False, w_min_iv=18.0,
        ),
        "Balanced 0DTE+1DTE · KEEP 35% · No TP": dict(
            w_entry_time="09:20", w_exit_time="15:25", w_sl_mode="per_leg_pct",
            w_leg_sl=35, w_on_single="keep_other_active", w_target_mode="none",
            w_dte_filter="0DTE + 1DTE", w_use_min_iv=False, w_min_iv=18.0,
        ),
        "Balanced 0DTE+1DTE · TRAIL 35% · No TP": dict(
            w_entry_time="09:20", w_exit_time="15:25", w_sl_mode="per_leg_pct",
            w_leg_sl=35, w_on_single="keep_other_trail_to_cost", w_target_mode="none",
            w_dte_filter="0DTE + 1DTE", w_use_min_iv=False, w_min_iv=18.0,
        ),
        "High-IV All Days (IV≥18%) · KEEP 40% · No TP": dict(
            w_entry_time="09:20", w_exit_time="15:25", w_sl_mode="per_leg_pct",
            w_leg_sl=40, w_on_single="keep_other_active", w_target_mode="none",
            w_dte_filter="All days", w_use_min_iv=True, w_min_iv=18.0,
        ),
        "Old Baseline (9:20, KEEP 25%, TP 65%, All Days)": dict(
            w_entry_time="09:20", w_exit_time="15:15", w_sl_mode="per_leg_pct",
            w_leg_sl=25, w_on_single="keep_other_active", w_target_mode="running_leg_decay_pct",
            w_leg_tp_decay=65, w_dte_filter="All days", w_use_min_iv=False, w_min_iv=18.0,
        ),
    }

    def _apply_preset_cb() -> None:
        chosen = st.session_state.get("w_preset_choice", "Custom")
        vals = PRESETS.get(chosen)
        if not vals:
            return
        for k, v in vals.items():
            st.session_state[k] = v

    with st.sidebar:
        st.header("⚙️ Strategy Settings")
        st.selectbox("🎯 Quick Preset", list(PRESETS.keys()), index=0, key="w_preset_choice")
        st.button("Apply Preset", on_click=_apply_preset_cb, use_container_width=True)
        st.divider()

        exp_flag_bt = st.selectbox("Data Series (Expiry)", ["WEEK", "MONTH"], index=0, key="bt_exp")
        avail = load_available_intraday_months(expiry_flag=exp_flag_bt, expiry_code=1)
        if avail:
            min_avail = date(avail[0][0], avail[0][1], 1)
            max_avail = date(avail[-1][0], avail[-1][1], 28)
            default_start, default_end = min_avail, min(date.today(), max_avail if max_avail < date.today() else date.today())
            st.success(f"{len(avail)} months ready ({avail[0][0]}-{avail[0][1]:02d} → {avail[-1][0]}-{avail[-1][1]:02d})")
        else:
            default_start, default_end = date(2025, 1, 1), date.today()
            st.info("No intraday Parquet built yet. Use the **Data Downloader** tab first!")

        dr = st.date_input("Backtest Date Range", value=(default_start, default_end), key="bt_range")
        bt_start, bt_end = (dr[0], dr[1]) if isinstance(dr, tuple) and len(dr) == 2 else (default_start, default_end)

        col_t1, col_t2 = st.columns(2)
        entry_time = col_t1.text_input("Entry Time (IST)", value="09:20", key="w_entry_time")
        exit_time = col_t2.text_input("Exit Time (IST)", value="15:15", key="w_exit_time")
        entry_fill_basis = st.selectbox("Entry Fill Basis", ["next_bar_open", "bar_close"], index=0)
        sl_fill_basis = st.selectbox("SL Fill Basis", ["bar_close", "next_bar_open", "sl_trigger"], index=0)

        st.subheader("Stop Loss & Directional Rule")
        sl_mode = st.selectbox(
            "SL Mode",
            ["per_leg_pct", "combined_pct", "combined_inr", "none"],
            format_func=lambda x: {
                "per_leg_pct": "Per-leg SL (% rise)",
                "combined_pct": "Combined SL (% rise)",
                "combined_inr": "Overall P&L SL (₹ loss)",
                "none": "No SL (Time exit only)",
            }[x],
            index=0,
            key="w_sl_mode",
        )
        leg_sl_pct = 0.20
        comb_sl_pct = 0.20
        comb_sl_inr = 5000.0
        if sl_mode == "per_leg_pct":
            leg_sl_pct = st.slider("Per-leg SL (% rise in premium)", 5, 100, 20, 5, key="w_leg_sl") / 100.0
        elif sl_mode == "combined_pct":
            comb_sl_pct = st.slider("Combined SL (% rise in credit)", 5, 100, 20, 5) / 100.0
        elif sl_mode == "combined_inr":
            comb_sl_inr = st.number_input("Max Loss per Trade (₹)", min_value=500.0, max_value=500000.0, value=5000.0, step=500.0)

        on_single = st.selectbox(
            "When 1 Leg Hits SL",
            ["exit_both", "keep_other_active", "keep_other_trail_to_cost"],
            format_func=lambda x: {
                "exit_both": "Exit both legs together",
                "keep_other_active": "Keep other leg active (directional)",
                "keep_other_trail_to_cost": "Keep other leg + trail SL to cost",
            }[x],
            index=0,
            key="w_on_single",
        )

        target_mode = st.selectbox(
            "Profit Target (Optional)",
            ["none", "running_leg_decay_pct", "per_leg_decay_pct", "combined_pct", "combined_inr"],
            format_func=lambda x: {
                "none": "None (hold to SL / time exit)",
                "running_leg_decay_pct": "Running leg decay TP (% drop after other leg SL)",
                "per_leg_decay_pct": "Per-leg decay TP (% drop on either leg)",
                "combined_pct": "Combined Target (% decay)",
                "combined_inr": "Combined Target (₹ profit)",
            }[x],
            index=0,
            key="w_target_mode",
        )
        comb_tgt_pct = 0.50
        comb_tgt_inr = 5000.0
        leg_tp_decay_pct = 0.80
        if target_mode == "combined_pct":
            comb_tgt_pct = st.slider("Combined Target (% decay)", 10, 95, 50, 5) / 100.0
        elif target_mode == "combined_inr":
            comb_tgt_inr = st.number_input("Target Profit (₹)", min_value=500.0, max_value=500000.0, value=5000.0, step=500.0)
        elif target_mode in ("running_leg_decay_pct", "per_leg_decay_pct"):
            leg_tp_decay_pct = (
                st.slider(
                    "Leg Decay TP (% drop from entry premium)",
                    10,
                    99,
                    80,
                    5,
                    help="Example: 80% means if the sold leg entered at ₹100, take profit once it drops to ₹20 or lower.",
                    key="w_leg_tp_decay",
                )
                / 100.0
            )

        st.subheader("Position Sizing & Lot Size")
        init_cap = st.number_input("Initial Capital (₹)", min_value=50000.0, max_value=100000000.0, value=1500000.0, step=50000.0)
        sizing_mode = st.selectbox(
            "Sizing Mode",
            ["historical_lot", "fixed_lots_custom_size", "fixed_quantity", "risk_based"],
            format_func=lambda x: {
                "historical_lot": "Historical Exchange Lot Size × Lots",
                "fixed_lots_custom_size": "Fixed Custom Lot Size × Lots",
                "fixed_quantity": "Fixed Total Quantity (ignore changes)",
                "risk_based": "Risk-Based (% of Capital at SL)",
            }[x],
            index=0,
        )
        fixed_lots = 1
        custom_lot_size = 65
        fixed_qty = 65
        risk_pct = 0.01
        skip_one_lot = True
        use_comp = True
        if sizing_mode == "historical_lot":
            fixed_lots = int(st.number_input("Lots", min_value=1, max_value=100, value=1, step=1))
        elif sizing_mode == "fixed_lots_custom_size":
            col_s1, col_s2 = st.columns(2)
            fixed_lots = int(col_s1.number_input("Lots", min_value=1, max_value=100, value=1, step=1))
            custom_lot_size = int(col_s2.number_input("Lot Size", min_value=1, max_value=500, value=65, step=5))
        elif sizing_mode == "fixed_quantity":
            fixed_qty = int(st.number_input("Fixed Quantity (units)", min_value=1, max_value=10000, value=65, step=5))
        else:
            risk_pct = st.slider("Risk per Trade (% of Capital)", 0.1, 10.0, 1.0, 0.1) / 100.0
            skip_one_lot = st.checkbox("Skip trade if 1 lot exceeds budget", value=True)
            use_comp = st.checkbox("Compound equity for sizing", value=True)

        # Monthly Lot Scale-Up (works with historical_lot & fixed_lots_custom_size)
        enable_scale_up = False
        scale_lots_per_month = 2
        scale_start_mode = "from_beginning"
        scale_start_year = None
        scale_max_lots = None
        if sizing_mode in ("historical_lot", "fixed_lots_custom_size"):
            with st.expander("📈 Monthly Lot Scale-Up (Optional)"):
                enable_scale_up = st.checkbox("Scale up lots each month (OFF = No scaling)", value=False)
                if enable_scale_up:
                    scale_lots_per_month = int(
                        st.number_input("Add lots each month (+)", min_value=1, max_value=50, value=2, step=1)
                    )
                    scale_start_mode = st.radio(
                        "Start scaling from",
                        ["from_beginning", "from_year"],
                        format_func=lambda x: "Beginning of backtest" if x == "from_beginning" else "Specific year (Jan 1)",
                        horizontal=True,
                    )
                    if scale_start_mode == "from_year":
                        avail_years = sorted({y for y, _, _ in avail}) if avail else list(range(2020, date.today().year + 1))
                        default_yi = avail_years.index(2024) if 2024 in avail_years else 0
                        scale_start_year = int(st.selectbox("Scale start year", avail_years, index=default_yi))
                    cap_val = int(
                        st.number_input("Max lots cap (0 = no cap)", min_value=0, max_value=1000, value=0, step=5)
                    )
                    scale_max_lots = cap_val if cap_val > 0 else None
                    when_txt = f"Jan {scale_start_year}" if (scale_start_mode == "from_year" and scale_start_year) else "first traded month"
                    st.caption(f"Starts at **{fixed_lots} lot(s)**, then **+{scale_lots_per_month} lot(s)/month** from **{when_txt}**.")

        with st.expander("📅 Edit Historical Lot-Size Schedule"):
            sched_df = pd.DataFrame(
                [
                    {"effective_from": s.effective_from.isoformat(), "lot_size": s.lot_size, "note": s.note}
                    for s in specs_cfg.lot_size_schedules
                ]
            )
            edited_sched_df = st.data_editor(sched_df, num_rows="dynamic", use_container_width=True, key="lot_editor")

        with st.expander("🌪 Volatility & Day Filters (Skip Days)", expanded=True):
            dte_choice = st.selectbox(
                "Days to Weekly Expiry (auto Thu→Tue shift Sep 2025)",
                ["All days", "0DTE only (Expiry Day)", "0DTE + 1DTE", "0DTE + 1DTE + 2DTE"],
                index=0,
                key="w_dte_filter",
            )
            allowed_dtes = {
                "All days": None,
                "0DTE only (Expiry Day)": [0],
                "0DTE + 1DTE": [0, 1],
                "0DTE + 1DTE + 2DTE": [0, 1, 2],
            }[dte_choice]

            day_map = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4}
            sel_days = st.multiselect("Trade Weekdays", list(day_map.keys()), default=list(day_map.keys()))
            allowed_wdays = [day_map[d] for d in sel_days]

            use_min_iv = st.checkbox("Require minimum entry IV % (VIX-proxy floor)", value=False, key="w_use_min_iv")
            min_iv = st.slider("Min Avg Entry IV %", 8.0, 35.0, 18.0, 1.0, key="w_min_iv") if use_min_iv else None

            use_gap = st.checkbox("Filter overnight gap %", value=False)
            max_gap = st.slider("Max |Gap| %", 0.2, 5.0, 0.8, 0.1) if use_gap else None

            use_or = st.checkbox("Filter opening range %", value=False)
            max_or = st.slider("Max Opening Range %", 0.1, 3.0, 0.5, 0.1) if use_or else None

            use_pr = st.checkbox("Filter previous-day range %", value=False)
            max_pr = st.slider("Max Prev-Day Range %", 0.5, 5.0, 1.5, 0.1) if use_pr else None

            use_prem_hi = st.checkbox("Skip high straddle premium % of spot", value=False)
            max_prem = st.slider("Max Straddle Prem %", 0.3, 4.0, 1.2, 0.1) if use_prem_hi else None

            use_iv = st.checkbox("Skip high entry IV %", value=False)
            max_iv = st.slider("Max Avg Entry IV %", 10.0, 60.0, 22.0, 1.0) if use_iv else None

        with st.expander("💸 Costs & Slippage"):
            apply_costs = st.checkbox("Apply statutory costs & brokerage", value=True)
            apply_slippage = st.checkbox("Apply slippage", value=True)
            slip_pts = st.number_input("Slippage per leg (pts)", min_value=0.0, max_value=10.0, value=0.5, step=0.1)

        run_btn = st.button("▶ Run Straddle Backtest", type="primary", use_container_width=True)
        cmp_btn = st.button("⚖ Compare 3 Directional Modes", use_container_width=True)

    # Parse editable lot-size schedule
    lot_schedule_override: list[LotSizeSchedule] = []
    for _, row in edited_sched_df.iterrows():
        try:
            lot_schedule_override.append(
                LotSizeSchedule(
                    effective_from=date.fromisoformat(str(row["effective_from"]).strip()),
                    lot_size=int(row["lot_size"]),
                    note=str(row.get("note", "")),
                )
            )
        except Exception:
            continue
    if not lot_schedule_override:
        lot_schedule_override = list(specs_cfg.lot_size_schedules)

    bt_cfg = StraddleConfig(
        entry_time_ist=entry_time.strip(),
        exit_time_ist=exit_time.strip(),
        entry_fill_basis=entry_fill_basis,
        sl_fill_basis=sl_fill_basis,
        sl_mode=sl_mode,
        leg_sl_pct=leg_sl_pct,
        combined_sl_pct=comb_sl_pct,
        combined_sl_inr=comb_sl_inr,
        on_single_leg_sl=on_single,
        target_mode=target_mode,
        combined_target_pct=comb_tgt_pct,
        combined_target_inr=comb_tgt_inr,
        leg_tp_decay_pct=leg_tp_decay_pct,
        allowed_weekdays=allowed_wdays,
        allowed_dtes=allowed_dtes,
        max_gap_pct=max_gap,
        max_opening_range_pct=max_or,
        max_prev_day_range_pct=max_pr,
        max_straddle_premium_pct=max_prem,
        min_entry_iv=min_iv,
        max_entry_iv=max_iv,
        initial_capital_inr=init_cap,
        sizing_mode=sizing_mode,
        fixed_lots=fixed_lots,
        custom_lot_size=custom_lot_size,
        fixed_quantity=fixed_qty,
        risk_per_trade_pct=risk_pct,
        skip_if_one_lot_exceeds_budget=skip_one_lot,
        use_compounding_equity=use_comp,
        enable_monthly_scale_up=enable_scale_up,
        scale_lots_per_month=scale_lots_per_month,
        scale_start_mode=scale_start_mode,
        scale_start_year=scale_start_year,
        scale_max_lots=scale_max_lots,
        apply_costs=apply_costs,
        apply_slippage=apply_slippage,
        slippage_points_per_leg=slip_pts,
    )

    tab_dl, tab_bt, tab_replay, tab_ref = st.tabs(
        ["📥 Data Downloader (2020–2026)", "📊 Backtest & P&L", "🔍 Trade Replay & Logs", "ℹ️ Lot Sizes & Notes"]
    )

    # ---------------- TAB 1: VISUAL DOWNLOAD MANAGER ----------------
    with tab_dl:
        st.subheader("DhanHQ 1-Minute Expired Options Downloader")
        st.caption(
            "Verified live: Dhan serves 1-min NIFTY options from **~Aug 2020** (`WEEK ec=1` recommended for intraday straddles, "
            "20× more liquid than monthly). Uses 2-day weekday chunks & SQLite WAL manifest so downloads are 100% resumable."
        )

        col_d1, col_d2, col_d3, col_d4, col_d5 = st.columns([1.2, 1.2, 0.9, 1.2, 0.9])
        dl_start = col_d1.date_input("Start Date", value=date(2020, 8, 1), min_value=date(2020, 1, 1), key="dl_start")
        dl_end = col_d2.date_input("End Date", value=date.today(), key="dl_end")
        dl_flag = col_d3.selectbox("Expiry", ["WEEK", "MONTH"], index=0, key="dl_flag")
        dl_offset = col_d4.slider("Strike Range (ATM±k)", 0, 10, 4, help="±4 = ±200 pts around ATM. Wider covers bigger trend days.")
        dl_rps = col_d5.slider(
            "Req/sec",
            1.0,
            5.0,
            4.0,
            0.5,
            help="DhanHQ's server rate-limits around ~3.5–4.0 req/s (HTTP 429 DH-904 above that causes retry stalls).",
        )

        dl_order = st.radio(
            "Download Order",
            ["newest", "oldest"],
            format_func=lambda x: "Newest → Oldest (backtest recent months while older years download)" if x == "newest" else "Oldest → Newest (2020 first)",
            horizontal=True,
        )
        has_caff = shutil.which("caffeinate") is not None
        keep_awake = st.checkbox(
            "Keep Mac awake while downloading (`caffeinate -i -s` — stops screen-off pauses; exits automatically when done)",
            value=has_caff,
            disabled=not has_caff,
            help="Keeps the download running even when the screen dims or turns off. Keep the lid open (or plugged in with an external monitor) so macOS doesn't force-sleep.",
        )

        n_chunks = len(build_weekday_chunks(dl_start, dl_end)) if dl_end >= dl_start else 0
        n_strikes = 2 * dl_offset + 1
        est_reqs = n_chunks * 2 * n_strikes
        est_mins = est_reqs / max(dl_rps, 0.5) / 60.0
        st.info(
            f"Plan: **{n_chunks:,} weekday chunks** × 2 sides (CE/PE) × {n_strikes} strikes (ATM±{dl_offset} = ±{dl_offset*50} pts) "
            f"= **{est_reqs:,} API requests** (approx. **{est_mins:.1f} min** at {dl_rps:.1f} req/s if starting fresh; already downloaded chunks are skipped automatically)."
        )

        alive, pid = is_downloader_pid_alive()
        prog = read_progress_snapshot()
        manifest = IntradayManifestStore()
        counts = manifest.summary_counts(expiry_flag=dl_flag, expiry_code=1, max_offset=dl_offset)

        b1, b2, b3, b4, b5 = st.columns(5)
        if b1.button("▶ Start / Resume Download", type="primary", disabled=alive, use_container_width=True):
            _spawn_downloader(
                start_d=dl_start,
                end_d=dl_end,
                expiry_flag=dl_flag,
                max_offset=dl_offset,
                order=dl_order,
                rps=dl_rps,
                keep_awake=keep_awake,
            )
            st.toast("Background download started! Progress will refresh below.", icon="🚀")
            time.sleep(0.8)
            st.rerun()

        if b2.button("⏸ Pause / Stop", disabled=not alive, use_container_width=True):
            STOP_FLAG_PATH.parent.mkdir(parents=True, exist_ok=True)
            STOP_FLAG_PATH.write_text("stop", encoding="utf-8")
            st.toast("Stop signal sent — finishing current request cleanly.", icon="⏸")

        if b3.button("🔄 Retry Failed", disabled=alive, use_container_width=True):
            _spawn_downloader(
                start_d=dl_start,
                end_d=dl_end,
                expiry_flag=dl_flag,
                max_offset=dl_offset,
                order=dl_order,
                rps=dl_rps,
                retry_failed=True,
                keep_awake=keep_awake,
            )
            st.toast("Retrying failed jobs in background.", icon="🔄")
            time.sleep(0.8)
            st.rerun()

        if b4.button("🧱 Rebuild Parquet", disabled=alive, use_container_width=True):
            with st.spinner("Rebuilding monthly Parquet files from raw JSON..."):
                stats = rebuild_all_parquets(expiry_flag=dl_flag, expiry_code=1)
            st.success(f"Rebuilt {len(stats)} monthly Parquet partitions ({sum(stats.values()):,} rows).")

        if b5.button("🔐 Check Dhan Auth", use_container_width=True):
            try:
                load_dotenv(REPO_ROOT / ".env", override=True)
                prof = DhanRollingOptionsClient(base_cfg.dhan).validate_auth()
                st.success(f"Auth Active · Plan: {prof.dataPlan} · Token valid till: {prof.tokenValidity}")
            except Exception as exc:
                st.error(f"Auth check failed: {exc}")

        # Status banner & progress bar
        state_lbl = "RUNNING" if alive else prog.get("state", "IDLE")
        total_jobs = counts.get("TOTAL", 0)
        done_jobs = counts.get("DONE", 0)
        pct = (done_jobs / total_jobs) if total_jobs > 0 else 0.0
        st.progress(min(max(pct, 0.0), 1.0), text=f"Status: **{state_lbl}** {f'(PID {pid})' if alive else ''} · {done_jobs:,} / {total_jobs:,} requests ({pct*100:.1f}%)")

        if prog.get("current") and alive:
            st.caption(f"Currently fetching: `{prog.get('current')}` · Updated: `{prog.get('updated_at', '')}`")
        if prog.get("last_error"):
            st.warning(f"Last error: `{prog.get('last_error')}`")

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Completed", f"{counts.get('COMPLETED', 0):,}")
        k2.metric("Empty / Hol", f"{counts.get('EMPTY', 0):,}")
        k3.metric("Failed", f"{counts.get('FAILED', 0):,}")
        k4.metric("Pending", f"{counts.get('PENDING', 0):,}")
        k5.metric("Speed", f"{prog.get('rate_per_min', 0):.0f}/min" if alive else "—")
        k6.metric("ETA", _fmt_eta(prog.get("eta_seconds")) if alive else "—")

        cov_df = manifest.monthly_coverage_df(expiry_flag=dl_flag, expiry_code=1, max_offset=dl_offset)
        _render_coverage_heatmap(cov_df)

        col_l1, col_l2 = st.columns([1.4, 1])
        with col_l1:
            st.markdown("**Live Download Log**")
            logs = read_recent_logs(limit=40)
            if logs:
                log_txt = "\n".join(f"[{r.get('ts','')[-14:-6]}] {r.get('level','')} {r.get('msg','')}" for r in reversed(logs))
                st.code(log_txt, language="text")
            else:
                st.caption("No logs yet.")
        with col_l2:
            st.markdown("**Ready Parquet Months (Usable Now)**")
            months_ready = load_available_intraday_months(expiry_flag=dl_flag, expiry_code=1)
            if months_ready:
                mr_df = pd.DataFrame(
                    [{"month": f"{y}-{m:02d}", "size_mb": round(p.stat().st_size / 1e6, 2)} for y, m, p in months_ready]
                )
                st.dataframe(mr_df, use_container_width=True, height=260)
            else:
                st.caption("No Parquet files flushed yet (flushed automatically after each month).")

        auto_ref = st.checkbox("Auto-refresh progress every 3s while running", value=True)
        if alive and auto_ref:
            time.sleep(3)
            st.rerun()

    # ---------------- RUN BACKTEST HANDLERS ----------------
    if run_btn:
        bars_df = load_intraday_bars(
            start_date=bt_start, end_date=bt_end, expiry_flag=exp_flag_bt, expiry_code=1
        )
        if bars_df.empty:
            st.session_state["bt_error"] = "No downloaded intraday Parquet data found for that date range. Download at least 1 month first!"
        else:
            st.session_state.pop("bt_error", None)
            with st.spinner("Running causal 1-minute Short Straddle backtest..."):
                res = run_straddle_backtest(
                    bars_df,
                    bt_cfg,
                    costs_cfg,
                    specs_cfg,
                    lot_schedule_override=lot_schedule_override,
                    start_date=bt_start,
                    end_date=bt_end,
                )
            st.session_state["straddle_res"] = res

    if cmp_btn:
        bars_df = load_intraday_bars(
            start_date=bt_start, end_date=bt_end, expiry_flag=exp_flag_bt, expiry_code=1
        )
        if bars_df.empty:
            st.session_state["bt_error"] = "No downloaded intraday Parquet data found for that date range."
        else:
            st.session_state.pop("bt_error", None)
            cmp_rows = []
            with st.spinner("Comparing Exit Both vs Keep Other Active vs Trail to Cost..."):
                for mode_name in ("exit_both", "keep_other_active", "keep_other_trail_to_cost"):
                    m_cfg = bt_cfg.model_copy(update={"on_single_leg_sl": mode_name})
                    m_res = run_straddle_backtest(
                        bars_df,
                        m_cfg,
                        costs_cfg,
                        specs_cfg,
                        lot_schedule_override=lot_schedule_override,
                        start_date=bt_start,
                        end_date=bt_end,
                    )
                    cmp_rows.append({"mode": mode_name, **m_res.summary})
                    if mode_name == on_single:
                        st.session_state["straddle_res"] = m_res
            st.session_state["straddle_cmp"] = pd.DataFrame(cmp_rows)

    # ---------------- TAB 2: BACKTEST & P&L ----------------
    with tab_bt:
        if "bt_error" in st.session_state:
            st.error(st.session_state["bt_error"])
        if "straddle_cmp" in st.session_state:
            st.subheader("Directional Mode Comparison")
            st.dataframe(st.session_state["straddle_cmp"], use_container_width=True)
            st.divider()
        if "straddle_res" in st.session_state:
            _render_backtest_analytics(st.session_state["straddle_res"])
        else:
            st.info("Configure your Straddle SL, directional leg rule, filters & lot sizing in the sidebar, then click **▶ Run Straddle Backtest**.")

    # ---------------- TAB 3: TRADE REPLAY & LOGS ----------------
    with tab_replay:
        res = st.session_state.get("straddle_res")
        if not res or not res.trades:
            st.info("Run a backtest first to inspect individual trade replays and logs.")
        else:
            st.subheader("Intraday 1-Minute Trade Replay")
            labels = [
                f"{t.trade_date} ({t.weekday}) · {int(t.strike)} · Net {_fmt_inr(t.net_pnl_inr)} · {t.overall_exit_reason}"
                for t in res.trades
            ]
            sel_idx = st.selectbox("Pick a Trade", range(len(labels)), format_func=lambda i: labels[i])
            tr = res.trades[sel_idx]
            tc1, tc2, tc3, tc4, tc5 = st.columns(5)
            tc1.metric("Net P&L", _fmt_inr(tr.net_pnl_inr))
            tc2.metric("Credit", f"{tr.combined_entry_credit:.1f} pts", f"CE {tr.ce_entry_price:.1f} / PE {tr.pe_entry_price:.1f}")
            tc3.metric("Lot / Qty", f"{tr.lots} × {tr.lot_size} = {tr.quantity}")
            tc4.metric("MFE / MAE", f"{_fmt_inr(tr.mfe_inr)}", f"MAE {_fmt_inr(tr.mae_inr)}")
            tc5.metric("Day Metrics", f"Gap {tr.gap_pct or 0:.2f}%", f"Prem {tr.straddle_prem_pct:.2f}%")

            rep = tr.replay
            if not rep.empty:
                fig_r = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    row_heights=[0.55, 0.45],
                    vertical_spacing=0.07,
                    specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
                )
                fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["ce"], name=f"CE {int(tr.strike)}", line=dict(color="#2563eb")), row=1, col=1)
                fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["pe"], name=f"PE {int(tr.strike)}", line=dict(color="#d97706")), row=1, col=1)
                if rep["ce_sl"].notna().any():
                    fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["ce_sl"], name="CE SL", line=dict(color="#2563eb", dash="dash")), row=1, col=1)
                if rep["pe_sl"].notna().any():
                    fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["pe_sl"], name="PE SL", line=dict(color="#d97706", dash="dash")), row=1, col=1)
                if "ce_tp" in rep.columns and rep["ce_tp"].notna().any():
                    fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["ce_tp"], name="CE Decay TP", line=dict(color="#16a34a", dash="dot")), row=1, col=1)
                if "pe_tp" in rep.columns and rep["pe_tp"].notna().any():
                    fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["pe_tp"], name="PE Decay TP", line=dict(color="#15803d", dash="dot")), row=1, col=1)
                fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["mtm_inr"], name="Running MTM (₹)", line=dict(color="#16a34a", width=2)), row=2, col=1, secondary_y=False)
                fig_r.add_trace(go.Scatter(x=rep["time_ist"], y=rep["spot"], name="NIFTY Spot", line=dict(color="#94a3b8", dash="dot", width=1.2)), row=2, col=1, secondary_y=True)
                fig_r.update_layout(height=500, margin=dict(l=40, r=40, t=30, b=25), title=f"{tr.trade_date} · Fixed Strike {int(tr.strike)} (CE out: {tr.ce_exit_time_ist} {tr.ce_exit_reason} | PE out: {tr.pe_exit_time_ist} {tr.pe_exit_reason})")
                st.plotly_chart(fig_r, use_container_width=True)

            st.subheader("Executed Trade Log")
            tdf = _trades_to_df(res)
            st.dataframe(tdf, use_container_width=True)
            st.download_button("⬇ Export Trades CSV", tdf.to_csv(index=False), "straddle_trades.csv", "text/csv")

            if res.skips:
                st.subheader(f"Skipped Days ({len(res.skips)})")
                sk_df = pd.DataFrame([vars(x) for x in res.skips])
                st.dataframe(sk_df, use_container_width=True)
                st.download_button("⬇ Export Skips CSV", sk_df.to_csv(index=False), "straddle_skips.csv", "text/csv")

    # ---------------- TAB 4: REFERENCE ----------------
    with tab_ref:
        st.subheader("Verified Historical NIFTY Lot Size Schedule")
        ref_df = pd.DataFrame(
            [{"Effective From": s.effective_from.isoformat(), "Lot Size": s.lot_size, "Note": s.note} for s in specs_cfg.lot_size_schedules]
        )
        st.dataframe(ref_df, use_container_width=True)
        st.markdown(
            """
            ### Key Implementation & Data Caveats
            - **OHLC-only 1-minute bars:** No tick-by-tick bid/ask quotes. Intraday SL trigger vs fill sequence within a single 1-minute bar is unobservable; default `sl_fill_basis="bar_close"` conservatively absorbs overshoot instead of pretending exact stop fills.
            - **Fixed-strike reconstruction:** DhanHQ returns rolling `ATM±k` buckets. This engine tracks the **exact fixed numeric strike** selected at entry throughout the day. If NIFTY moves beyond `±50 × max_offset` intraday, missing minutes are counted (`missing_bars`) and never fabricated.
            - **Verified DhanHQ availability (tested 2026-12-25):** Data begins around **2020-08-03** (`2020-07-15` returned 0 rows). `WEEK ec=1` is the liquid weekly contract (~20× higher volume than `MONTH ec=1`). Max request span is 2 calendar days (`toDate - fromDate <= 1`).
            - **Effective-dated costs:** Uses real historical STT (`0.05% → 0.0625% → 0.10% → 0.15%`), NSE txn charges, GST (18%), stamp duty, SEBI fees, and brokerage (₹20/order), plus configurable per-leg slippage.
            - **45-DTE Iron Condor archive:** Preserved untouched in `src/nifty_research/ui/dashboard.py` and `config/strategy_ic_45dte.yaml`.
            """
        )


if __name__ == "__main__":
    main()
