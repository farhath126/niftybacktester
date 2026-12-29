"""Clean, intuitive, P&L-first local Streamlit dashboard for NIFTY 50 options research.

Safety guarantees:
- NEVER silently starts any historical download or calls external APIs.
- NEVER modifies raw data under `data/raw/` or `data_store/raw/`.
- No live trading controls.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nifty_research.backtest.event_engine import EventDrivenICBacktester
from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    apply_dotted_override,
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)

st.set_page_config(
    page_title="NIFTY 45-DTE Iron Condor Research",
    page_icon="📊",
    layout="wide",
)

# Light visual polish for clean KPI cards & readability
st.markdown(
    """
    <style>
      div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 14px;
      }
      div[data-testid="stMetricLabel"] { font-size: 0.82rem; color: #475569; }
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      .subtle-note { color: #64748b; font-size: 0.85rem; margin-top: -6px; margin-bottom: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _load_json(path_str: str) -> dict | list | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_csv(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    if not p.exists() or p.stat().st_size <= 2:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def _load_parquet(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


def _fmt_inr(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    sign = "−" if val < 0 else ""
    return f"{sign}₹{abs(float(val)):,.0f}"


def _fmt_inr_exact(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    sign = "−" if val < 0 else ""
    return f"{sign}₹{abs(float(val)):,.2f}"


def _load_active_bundle(bundle_key: str) -> dict[str, Any]:
    """Return normalized dict of summary, trades, legs, skips, equity_curve, monthly_hm, yearly."""
    if bundle_key == "__live__" and "live_bt" in st.session_state:
        return st.session_state["live_bt"]

    bdir = Path("data_store/reports/portfolio_analytics") / bundle_key
    return {
        "label": bundle_key,
        "summary": _load_json(str(bdir / "portfolio_summary.json")) or {},
        "trades": _load_csv(str(bdir / "trades_detailed.csv")),
        "legs": _load_csv(str(bdir / "legs_detailed.csv")),
        "skips": _load_csv(str(bdir / "skips_detailed.csv")),
        "equity": _load_csv(str(bdir / "equity_curve.csv")),
        "monthly_hm": pd.read_csv(bdir / "monthly_pnl_heatmap.csv", index_col=0)
        if (bdir / "monthly_pnl_heatmap.csv").exists() and (bdir / "monthly_pnl_heatmap.csv").stat().st_size > 2
        else pd.DataFrame(),
        "yearly": _load_csv(str(bdir / "yearly_performance.csv")),
        "iv_regime": _load_csv(str(bdir / "perf_by_iv_regime.csv")),
    }


def _color_pnl(val: Any) -> str:
    try:
        v = float(val)
    except Exception:
        return ""
    if v > 0:
        return "color: #15803d; font-weight: 600;"
    if v < 0:
        return "color: #b91c1c; font-weight: 600;"
    return "color: #64748b;"


def main() -> None:
    specs_cfg = load_market_specs_config("config/market_specs.yaml")
    costs_cfg = load_execution_costs_config("config/execution_costs.yaml")
    calendar = MarketCalendar(specs_cfg)

    # Header
    st.title("NIFTY 45-DTE Iron Condor — Research Dashboard")
    st.markdown(
        '<p class="subtle-note">Real NSE UDiFF Bhavcopy EOD (Jul 2024 – Dec 2026) • '
        'Synchronized close triggers • Zero-volume fills blocked • Research only (no live trading)</p>',
        unsafe_allow_html=True,
    )

    # Compact Run Selector Bar
    options = {
        "research_variant_2p5pct": "Research 2.5% Budget — With Slippage (Default)",
        "research_variant_2p5pct_no_slip": "Research 2.5% Budget — Without Slippage",
        "strict_v1_0p5pct": "Strict v1 (0.5% = ₹7,500 Budget — 0 Trades)",
    }
    if "live_bt" in st.session_state:
        options = {"__live__": f"Latest Custom Run: {st.session_state['live_bt']['label']}", **options}

    top_l, top_r = st.columns([3, 2])
    with top_l:
        chosen_key = st.selectbox(
            "Active Backtest View",
            list(options.keys()),
            format_func=lambda k: options[k],
            label_visibility="collapsed",
        )
    with top_r:
        cov = _load_json("data/processed/bhavcopy_coverage_audit/data_coverage_audit.json") or {}
        comp_pct = float(cov.get("all_four_legs_complete_pct", 0.0))
        if cov.get("verdict") == "PASS":
            st.success(f"Data Quality: PASS ({comp_pct:.0f}% complete)")
        else:
            st.warning(f"EOD OHLC Only • Strict open>0 audit: {comp_pct:.0f}% (no intraday quotes)")

    bundle = _load_active_bundle(chosen_key)
    s = bundle["summary"]
    tdf: pd.DataFrame = bundle["trades"]
    ldf: pd.DataFrame = bundle["legs"]
    skdf: pd.DataFrame = bundle["skips"]
    eqdf: pd.DataFrame = bundle["equity"]

    # ------------------------------------------------------------------
    # 4 CLEAN TABS
    # ------------------------------------------------------------------
    tab_ov, tab_tr, tab_bt, tab_data = st.tabs(
        ["📊 P&L Overview", "🔍 Trades & Replay", "🧪 Run Backtest", "🗂️ Data & Exports"]
    )

    # ==================================================================
    # TAB 1: P&L OVERVIEW
    # ==================================================================
    with tab_ov:
        net_pnl = float(s.get("net_pnl_inr", 0.0))
        gross_pnl = float(s.get("gross_pnl_inr", 0.0))
        ret_pct = float(s.get("return_pct", 0.0))
        dd_pct = float(s.get("max_drawdown_pct", 0.0))
        dd_inr = float(s.get("max_drawdown_inr", 0.0))
        charges = float(s.get("total_charges_inr", 0.0))
        slip = float(s.get("total_slippage_inr", 0.0))
        n_tr = int(s.get("total_trades", 0))
        n_sk = int(s.get("total_skips_and_rejections", 0))
        wr = float(s.get("win_rate_pct", 0.0))
        pf = s.get("profit_factor", 0.0)

        # Row 1: Primary P&L KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Net P&L (after costs & slip)", _fmt_inr_exact(net_pnl), f"{ret_pct:+.2f}% on ₹15L")
        c2.metric("Gross P&L", _fmt_inr_exact(gross_pnl), f"Slippage: {_fmt_inr(slip)}")
        c3.metric("Total Statutory & Brokerage", _fmt_inr_exact(charges), f"Avg: {_fmt_inr(charges/n_tr if n_tr else 0)}/trade")
        c4.metric("Max Drawdown", f"{dd_pct:.2f}%", _fmt_inr_exact(dd_inr), delta_color="inverse")

        # Row 2: Trade Stats KPIs
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Executed / Skipped", f"{n_tr} / {n_sk}", "Monthly 45-DTE cycles")
        c6.metric("Win Rate", f"{wr:.1f}%", f"{int(round(wr*n_tr/100)) if n_tr else 0} wins / {n_tr - (int(round(wr*n_tr/100)) if n_tr else 0)} losses")
        c7.metric("Profit Factor", f"{pf:.2f}" if pf is not None else "∞", f"Expectancy: {_fmt_inr(s.get('expectancy_inr', 0))}/trade")
        c8.metric("Best / Worst Trade", _fmt_inr(s.get("largest_winning_trade_inr", 0)), f"Worst: {_fmt_inr(s.get('largest_losing_trade_inr', 0))}")

        # Quick plain-English insight strip
        if not tdf.empty and "exit_reason" in tdf.columns:
            vc = tdf["exit_reason"].value_counts().to_dict()
            tp_df = tdf[tdf["exit_reason"] == "PROFIT_TARGET"]
            tp_bad = int((tp_df["gross_pnl_inr"] < 0).sum()) if not tp_df.empty else 0
            st.caption(
                f"**Exit summary:** `PROFIT_TARGET: {vc.get('PROFIT_TARGET', 0)}` • "
                f"`STOP_LOSS: {vc.get('STOP_LOSS', 0)}` • "
                f"`TIME_EXIT: {vc.get('TIME_EXIT', 0)}` • "
                f"`EXPIRY: {vc.get('EXPIRY_SETTLEMENT', 0)}`  |  "
                f"**Losing PROFIT_TARGET exits:** `{tp_bad} / {len(tp_df)}`  |  "
                f"**Ending Equity:** `{_fmt_inr_exact(s.get('ending_capital_inr', 1_500_000.0))}`"
            )
            if s.get("currently_underwater"):
                st.info("Note: Equity is currently below its prior peak (unrecovered drawdown shown transparently).")
        elif chosen_key == "strict_v1_0p5pct":
            st.info(
                "Under strict v1 (`0.5%` of `₹15L` = **`₹7,500`** max expiry risk), **0 of 29** monthly trades fit 1 lot "
                "(actual 1-lot 500-pt-wing risk is `₹8,856–₹28,920`). Switch the dropdown above to inspect the **Research 2.5% Budget** runs."
            )

        # Charts side by side: Equity Curve + Drawdown
        if not eqdf.empty:
            x_col = "date" if "date" in eqdf.columns else "timestamp"
            y_col = "equity" if "equity" in eqdf.columns else "equity_inr"
            g1, g2 = st.columns(2)
            with g1:
                fig_eq = px.line(eqdf, x=x_col, y=y_col, title="Equity Curve (₹)")
                fig_eq.update_traces(line_color="#1d4ed8", line_width=2.2)
                fig_eq.add_hline(y=float(s.get("starting_capital_inr", 1_500_000)), line_dash="dot", line_color="#94a3b8")
                fig_eq.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="₹", xaxis_title="")
                st.plotly_chart(fig_eq, use_container_width=True)
            with g2:
                fig_dd = px.area(eqdf, x=x_col, y="drawdown_pct", title="Drawdown (%)")
                fig_dd.update_traces(line_color="#b91c1c", fillcolor="rgba(185, 28, 28, 0.16)")
                fig_dd.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="%", xaxis_title="")
                st.plotly_chart(fig_dd, use_container_width=True)

        # Trade-by-Trade Net P&L Bar Chart (most intuitive visual!)
        if not tdf.empty:
            plot_df = tdf.copy().sort_values("entry_date")
            plot_df["Outcome"] = plot_df["net_pnl_inr"].apply(lambda v: "Winner" if v > 0 else "Loser")
            fig_bar = px.bar(
                plot_df,
                x="expiry_date",
                y="net_pnl_inr",
                color="Outcome",
                color_discrete_map={"Winner": "#16a34a", "Loser": "#dc2626"},
                hover_data=["entry_date", "exit_date", "exit_reason", "strikes", "gross_pnl_inr", "total_costs_inr", "total_slippage_inr"],
                title="Net P&L by Monthly Expiry (₹)",
            )
            fig_bar.add_hline(y=0, line_color="#475569", line_width=1)
            fig_bar.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Net P&L (₹)", xaxis_title="Expiry")
            st.plotly_chart(fig_bar, use_container_width=True)

            # Heatmap + Annual Table side by side
            h1, h2 = st.columns([3, 2])
            with h1:
                hm = bundle["monthly_hm"]
                if not hm.empty:
                    fig_hm = px.imshow(
                        hm,
                        text_auto=".0f",
                        aspect="auto",
                        color_continuous_scale="RdYlGn",
                        color_continuous_midpoint=0,
                        labels={"x": "Month", "y": "Year", "color": "Net P&L (₹)"},
                        title="Monthly Net P&L Heatmap (₹)",
                    )
                    fig_hm.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_hm, use_container_width=True)
            with h2:
                st.markdown("**Yearly Summary**")
                ydf = bundle["yearly"]
                if not ydf.empty:
                    disp_y = ydf.rename(
                        columns={
                            "year": "Year", "trades": "Trades", "win_rate_pct": "Win %",
                            "gross_pnl_inr": "Gross (₹)", "total_costs_inr": "Costs (₹)",
                            "net_pnl_inr": "Net P&L (₹)", "return_on_initial_cap_pct": "Ret %",
                        }
                    )
                    st.dataframe(
                        disp_y.style.format(
                            {"Win %": "{:.1f}%", "Gross (₹)": "{:,.0f}", "Costs (₹)": "{:,.0f}", "Net P&L (₹)": "{:,.0f}", "Ret %": "{:+.2f}%"}
                        ).map(_color_pnl, subset=["Net P&L (₹)"]),
                        use_container_width=True,
                        hide_index=True,
                    )
                ivdf = bundle["iv_regime"]
                if not ivdf.empty:
                    st.markdown("**By Entry IV Regime**")
                    st.dataframe(
                        ivdf[["iv_regime", "trades", "win_rate_pct", "net_pnl_inr"]]
                        .rename(columns={"iv_regime": "IV Regime", "trades": "Trades", "win_rate_pct": "Win %", "net_pnl_inr": "Net P&L (₹)"})
                        .style.format({"Win %": "{:.1f}%", "Net P&L (₹)": "{:,.0f}"})
                        .map(_color_pnl, subset=["Net P&L (₹)"]),
                        use_container_width=True,
                        hide_index=True,
                    )

        # Quick side-by-side With Slippage vs Without Slippage comparison card
        s_on = _load_json("data_store/reports/portfolio_analytics/research_variant_2p5pct/portfolio_summary.json")
        s_off = _load_json("data_store/reports/portfolio_analytics/research_variant_2p5pct_no_slip/portfolio_summary.json")
        if isinstance(s_on, dict) and isinstance(s_off, dict):
            with st.expander("Compare: With Slippage vs Without Slippage (Fixed Engine)"):
                cmp_df = pd.DataFrame(
                    [
                        {
                            "Mode": "With Slippage (default)",
                            "Trades": s_on["total_trades"],
                            "Gross (₹)": s_on["gross_pnl_inr"],
                            "Slippage (₹)": s_on["total_slippage_inr"],
                            "Costs (₹)": s_on["total_charges_inr"],
                            "Net P&L (₹)": s_on["net_pnl_inr"],
                            "Win %": s_on["win_rate_pct"],
                        },
                        {
                            "Mode": "Without Slippage",
                            "Trades": s_off["total_trades"],
                            "Gross (₹)": s_off["gross_pnl_inr"],
                            "Slippage (₹)": s_off["total_slippage_inr"],
                            "Costs (₹)": s_off["total_charges_inr"],
                            "Net P&L (₹)": s_off["net_pnl_inr"],
                            "Win %": s_off["win_rate_pct"],
                        },
                    ]
                )
                st.dataframe(
                    cmp_df.style.format(
                        {"Gross (₹)": "{:,.2f}", "Slippage (₹)": "{:,.2f}", "Costs (₹)": "{:,.2f}", "Net P&L (₹)": "{:,.2f}", "Win %": "{:.1f}%"}
                    ).map(_color_pnl, subset=["Net P&L (₹)"]),
                    use_container_width=True,
                    hide_index=True,
                )

    # ==================================================================
    # TAB 2: TRADES & INDIVIDUAL REPLAY
    # ==================================================================
    with tab_tr:
        if tdf.empty:
            st.info("No executed trades in this view.")
        else:
            f1, f2 = st.columns([2, 3])
            reasons = ["ALL"] + sorted(tdf["exit_reason"].unique().tolist())
            sel_reason = f1.selectbox("Filter by Exit Reason", reasons)
            outcome_f = f2.radio("Outcome", ["All", "Winners Only", "Losers Only"], horizontal=True)

            view_t = tdf.copy()
            if sel_reason != "ALL":
                view_t = view_t[view_t["exit_reason"] == sel_reason]
            if outcome_f == "Winners Only":
                view_t = view_t[view_t["net_pnl_inr"] > 0]
            elif outcome_f == "Losers Only":
                view_t = view_t[view_t["net_pnl_inr"] <= 0]

            cols_keep = [
                c for c in [
                    "entry_date", "exit_date", "expiry_date", "holding_calendar_days",
                    "lots", "lot_size", "quantity", "strikes", "entry_credit_pts",
                    "exit_cost_pts", "gross_pnl_inr", "total_slippage_inr",
                    "total_costs_inr", "net_pnl_inr", "exit_reason",
                ] if c in view_t.columns
            ]
            rename_map = {
                "entry_date": "Entry", "exit_date": "Exit", "expiry_date": "Expiry",
                "holding_calendar_days": "Days", "lots": "Lots", "lot_size": "Lot Size",
                "quantity": "Qty", "strikes": "PE Wing/Short | CE Short/Wing",
                "entry_credit_pts": "Credit (pts)", "exit_cost_pts": "Exit Cost (pts)",
                "gross_pnl_inr": "Gross (₹)", "total_slippage_inr": "Slip (₹)",
                "total_costs_inr": "Costs (₹)", "net_pnl_inr": "Net P&L (₹)",
                "exit_reason": "Exit Reason",
            }
            disp_t = view_t[cols_keep].rename(columns=rename_map)
            fmt_dict = {
                c: "{:,.2f}" for c in ["Credit (pts)", "Exit Cost (pts)", "Gross (₹)", "Slip (₹)", "Costs (₹)", "Net P&L (₹)"] if c in disp_t.columns
            }
            pnl_cols = [c for c in ["Gross (₹)", "Net P&L (₹)"] if c in disp_t.columns]
            st.dataframe(
                disp_t.style.format(fmt_dict).map(_color_pnl, subset=pnl_cols),
                use_container_width=True,
                hide_index=True,
            )

            # Individual Trade Replay
            st.divider()
            st.subheader("Individual Trade Replay")
            trade_opts = {
                r.position_id: f"{r.entry_date} → {r.exit_date} (Exp {r.expiry_date}) | {r.exit_reason} | {_fmt_inr_exact(r.net_pnl_inr)}"
                for r in tdf.itertuples(index=False)
            }
            chosen_pid = st.selectbox("Choose a trade to inspect leg-by-leg", list(trade_opts.keys()), format_func=lambda k: trade_opts[k])
            tr_row = tdf[tdf["position_id"] == chosen_pid].iloc[0]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Filled Credit", f"{tr_row.get('entry_credit_pts', 0):.2f} pts")
            k2.metric("Exit Cost", f"{tr_row.get('exit_cost_pts', 0):.2f} pts")
            k3.metric("Gross P&L", _fmt_inr_exact(tr_row.get("gross_pnl_inr", 0)))
            k4.metric("Costs + Slip", _fmt_inr_exact(float(tr_row.get("total_costs_inr", 0)) + float(tr_row.get("total_slippage_inr", 0))))
            k5.metric("Net P&L", _fmt_inr_exact(tr_row.get("net_pnl_inr", 0)))

            if not ldf.empty:
                sub_legs = ldf[ldf["position_id"] == chosen_pid].copy()
                if not sub_legs.empty:
                    st.markdown("**Leg-Level Execution Log (with Volumes & Signal Prices)**")
                    lcols = [
                        c for c in [
                            "leg_name", "strike", "option_type", "opening_side", "quantity",
                            "signal_date", "signal_price", "entry_date", "entry_fill_price", "entry_volume",
                            "exit_trigger_date", "exit_trigger_price", "exit_date", "exit_fill_price", "exit_volume",
                            "gross_pnl_inr", "net_pnl_inr",
                        ] if c in sub_legs.columns
                    ]
                    st.dataframe(
                        sub_legs[lcols].style.map(_color_pnl, subset=[c for c in ["gross_pnl_inr", "net_pnl_inr"] if c in lcols]),
                        use_container_width=True,
                        hide_index=True,
                    )

                    # 4-Leg historical premium chart from Bhavcopy
                    bhav_pq = _load_parquet("data/processed/bhavcopy/nifty_options_eod.parquet")
                    if not bhav_pq.empty:
                        bd = bhav_pq.copy()
                        bd["trade_date"] = pd.to_datetime(bd["trade_date"]).dt.date
                        bd["expiry_date"] = pd.to_datetime(bd["expiry_date"]).dt.date
                        exp_dt = date.fromisoformat(str(tr_row["expiry_date"]))
                        e_dt = date.fromisoformat(str(tr_row["entry_date"]))
                        x_dt = date.fromisoformat(str(tr_row["exit_date"]))
                        fig = go.Figure()
                        for lg in sub_legs.itertuples(index=False):
                            s_df = bd[
                                (bd["expiry_date"] == exp_dt)
                                & (bd["strike"] == float(lg.strike))
                                & (bd["option_type"] == str(lg.option_type))
                                & (bd["trade_date"] >= e_dt)
                                & (bd["trade_date"] <= x_dt)
                            ].sort_values("trade_date")
                            if not s_df.empty:
                                fig.add_trace(
                                    go.Scatter(
                                        x=s_df["trade_date"], y=s_df["close"],
                                        mode="lines+markers",
                                        name=f"{lg.leg_name} ({int(lg.strike)} {lg.option_type})",
                                    )
                                )
                        fig.update_layout(
                            title=f"4-Leg Daily Closing Premiums ({e_dt} → {x_dt})",
                            yaxis_title="Option Close (₹)",
                            height=330,
                            margin=dict(l=10, r=10, t=40, b=10),
                        )
                        st.plotly_chart(fig, use_container_width=True)

        # Skipped / Rejected Signals expander
        st.divider()
        with st.expander(f"Skipped / Rejected Signals ({len(skdf)})"):
            if skdf.empty:
                st.info("No skipped signals.")
            else:
                st.dataframe(skdf, use_container_width=True, hide_index=True)

    # ==================================================================
    # TAB 3: RUN BACKTEST
    # ==================================================================
    with tab_bt:
        st.subheader("Run a Custom Local Backtest (Zero Downloads)")
        cfg_files = sorted(str(p) for p in Path("config").glob("*ic*.yaml") if "optimization" not in p.name)
        chosen_cfg = st.selectbox("Base Config", cfg_files or ["config/research_variant_ic_45dte_eod_2p5pct.yaml"])
        base_strat = load_strategy_config(chosen_cfg)

        with st.form("custom_bt_form"):
            c1, c2, c3, c4 = st.columns(4)
            s_delta = c1.slider("Short Delta", 0.12, 0.35, float(abs(base_strat.legs.short_ce_delta)), 0.01)
            wing = c2.select_slider("Wing Width (pts)", [200, 300, 400, 500, 750, 1000], value=500)
            tp_pct = c3.slider("Profit Target (% credit)", 0.20, 0.80, float(base_strat.exits.profit_target_credit_pct), 0.05)
            sl_mult = c4.slider("Stop Loss (× credit)", 1.5, 3.5, float(base_strat.exits.stop_loss_credit_multiple), 0.25)

            c5, c6, c7, c8 = st.columns(4)
            t_exit = c5.slider("Time Exit (DTE)", 7, 30, int(base_strat.exits.time_exit_calendar_dte), 1)
            cap = c6.number_input("Capital (₹)", 100_000.0, 50_000_000.0, float(base_strat.portfolio.initial_capital), 100_000.0)
            risk_pct = c7.number_input("Risk Budget (%)", 0.1, 10.0, float(base_strat.portfolio.max_expiry_risk_pct * 100), 0.5) / 100.0
            apply_slip = c8.checkbox("Apply Slippage", value=True)

            bhav_all = _load_parquet("data/processed/bhavcopy/nifty_options_eod.parquet")
            if not bhav_all.empty:
                d_all = sorted(pd.to_datetime(bhav_all["trade_date"]).dt.date.unique())
                dr = st.date_input("Date Range", value=(d_all[0], d_all[-1]), min_value=d_all[0], max_value=d_all[-1])
            else:
                dr = None
            submitted = st.form_submit_button("Run Backtest Now", type="primary")

        if submitted and not bhav_all.empty and dr and len(dr) == 2:
            with st.spinner("Running event-driven backtest (synchronized close, vol > 0)..."):
                sub = bhav_all.copy()
                sub["trade_date"] = pd.to_datetime(sub["trade_date"]).dt.date
                sub["expiry_date"] = pd.to_datetime(sub["expiry_date"]).dt.date
                sub = sub[(sub["trade_date"] >= dr[0]) & (sub["trade_date"] <= dr[1])]
                ov = apply_dotted_override(
                    base_strat,
                    {
                        "legs.short_ce_delta": s_delta,
                        "legs.short_pe_delta": -s_delta,
                        "legs.long_ce_wing_points": float(wing),
                        "legs.long_pe_wing_points": float(wing),
                        "exits.profit_target_credit_pct": tp_pct,
                        "exits.stop_loss_credit_multiple": sl_mult,
                        "exits.time_exit_calendar_dte": t_exit,
                        "portfolio.initial_capital": cap,
                        "portfolio.max_expiry_risk_pct": risk_pct,
                    },
                )
                eng = EventDrivenICBacktester(
                    strategy_cfg=ov, costs_cfg=costs_cfg, market_specs_cfg=specs_cfg,
                    trigger_basis="synchronized_close", require_positive_volume_for_fill=True,
                    apply_slippage=apply_slip,
                )
                res = eng.run(sub)
                # Build same bundle dict for instant viewing in Tabs 1 & 2
                audit_by_exp = {a.expiry_date: a for a in res.entry_audits}
                t_rows, l_rows = [], []
                for t in res.trades:
                    aud = audit_by_exp.get(t.expiry_date.isoformat())
                    ce = next((l for l in t.legs if l.leg_name == "short_ce"), None)
                    lce = next((l for l in t.legs if l.leg_name == "long_ce"), None)
                    pe = next((l for l in t.legs if l.leg_name == "short_pe"), None)
                    lpe = next((l for l in t.legs if l.leg_name == "long_pe"), None)
                    t_rows.append(
                        {
                            "position_id": t.position_id, "expiry_date": t.expiry_date.isoformat(),
                            "entry_date": t.entry_date.isoformat(), "exit_date": t.exit_date.isoformat(),
                            "holding_calendar_days": t.holding_calendar_days,
                            "lots": t.lots, "lot_size": t.lot_size, "quantity": t.lots * t.lot_size,
                            "strikes": f"{int(lpe.strike)}/{int(pe.strike)}/{int(ce.strike)}/{int(lce.strike)}" if (ce and lce and pe and lpe) else "",
                            "entry_credit_pts": t.entry_credit_fill_points, "exit_cost_pts": t.exit_cost_fill_points,
                            "gross_pnl_inr": t.gross_pnl_inr, "total_slippage_inr": t.total_slippage_inr,
                            "total_costs_inr": t.total_costs_inr, "net_pnl_inr": t.net_pnl_inr,
                            "exit_reason": t.exit_reason.value,
                            "exit_year": t.exit_date.year, "exit_month": t.exit_date.month,
                            "short_ce_iv": aud.short_ce_iv if aud else None,
                        }
                    )
                    for lg in t.legs:
                        l_rows.append({"position_id": t.position_id, "expiry_date": t.expiry_date.isoformat(), "exit_reason": t.exit_reason.value, **lg.model_dump(mode="json")})
                live_tdf = pd.DataFrame(t_rows)
                live_eq = pd.DataFrame([e.model_dump(mode="json") for e in res.equity_curve])
                hm = live_tdf.pivot_table(index="exit_year", columns="exit_month", values="net_pnl_inr", aggfunc="sum", fill_value=0.0) if not live_tdf.empty else pd.DataFrame()
                wins = live_tdf[live_tdf["net_pnl_inr"] > 0] if not live_tdf.empty else pd.DataFrame()
                losses = live_tdf[live_tdf["net_pnl_inr"] <= 0] if not live_tdf.empty else pd.DataFrame()
                gl = abs(float(losses["net_pnl_inr"].sum())) if not losses.empty else 0.0
                gw = float(wins["net_pnl_inr"].sum()) if not wins.empty else 0.0
                st.session_state["live_bt"] = {
                    "label": f"Δ{s_delta:.2f} W{wing} TP{int(tp_pct*100)}% SL{sl_mult}x {'Slip' if apply_slip else 'NoSlip'}",
                    "summary": {
                        "starting_capital_inr": cap,
                        "ending_capital_inr": res.final_equity_inr,
                        "gross_pnl_inr": sum(t.gross_pnl_inr for t in res.trades),
                        "total_slippage_inr": sum(t.total_slippage_inr for t in res.trades),
                        "total_charges_inr": sum(t.total_costs_inr for t in res.trades),
                        "net_pnl_inr": res.realized_pnl_inr,
                        "return_pct": (res.realized_pnl_inr / cap * 100.0) if cap else 0.0,
                        "max_drawdown_pct": min((e.drawdown_pct for e in res.equity_curve), default=0.0),
                        "max_drawdown_inr": min((e.drawdown_inr for e in res.equity_curve), default=0.0),
                        "total_trades": len(res.trades),
                        "total_skips_and_rejections": len(res.skips),
                        "win_rate_pct": (len(wins) / len(live_tdf) * 100.0) if not live_tdf.empty else 0.0,
                        "profit_factor": (gw / gl) if gl > 0 else (None if gw > 0 else 0.0),
                        "expectancy_inr": (res.realized_pnl_inr / len(res.trades)) if res.trades else 0.0,
                        "largest_winning_trade_inr": float(live_tdf["net_pnl_inr"].max()) if not live_tdf.empty else 0.0,
                        "largest_losing_trade_inr": float(live_tdf["net_pnl_inr"].min()) if not live_tdf.empty else 0.0,
                    },
                    "trades": live_tdf,
                    "legs": pd.DataFrame(l_rows),
                    "skips": pd.DataFrame([sk.model_dump(mode="json") for sk in res.skips]),
                    "equity": live_eq,
                    "monthly_hm": hm,
                    "yearly": pd.DataFrame(),
                    "iv_regime": pd.DataFrame(),
                }
                st.success(
                    f"Done! **{len(res.trades)} trades**, **{len(res.skips)} skipped**, "
                    f"Net P&L **{_fmt_inr_exact(res.realized_pnl_inr)}**. Switch the top dropdown to **Latest Custom Run** to inspect charts!"
                )

    # ==================================================================
    # TAB 4: DATA & EXPORTS
    # ==================================================================
    with tab_data:
        st.subheader("One-Click Exports")
        ex_cols = st.columns(3)
        if not tdf.empty:
            ex_cols[0].download_button("⬇ Download Trades CSV", tdf.to_csv(index=False).encode("utf-8"), "trades.csv", "text/csv")
        if not ldf.empty:
            ex_cols[1].download_button("⬇ Download Leg-Level Log CSV", ldf.to_csv(index=False).encode("utf-8"), "legs_detailed.csv", "text/csv")
        if not skdf.empty:
            ex_cols[2].download_button("⬇ Download Skipped Trades CSV", skdf.to_csv(index=False).encode("utf-8"), "skips.csv", "text/csv")

        st.divider()
        st.subheader("Historical Data Summary (Read-Only)")
        bhav_pq = _load_parquet("data/processed/bhavcopy/nifty_options_eod.parquet")
        d1, d2, d3 = st.columns(3)
        if not bhav_pq.empty:
            dates = sorted(pd.to_datetime(bhav_pq["trade_date"]).dt.date.unique())
            d1.metric("NSE Bhavcopy Days", f"{len(dates):,}", f"{dates[0]} → {dates[-1]}")
            d2.metric("NIFTY Monthly Rows", f"{len(bhav_pq):,}", f"{bhav_pq['expiry_date'].nunique()} expiries")
        else:
            d1.metric("NSE Bhavcopy Days", "0")
        rec_pq = _load_parquet("data/processed/fixed_contracts/fixed_contracts.parquet")
        d3.metric("Dhan 1-Min Reconstructed Bars", f"{len(rec_pq):,}", "Sample: 2025-06-02 (ATM±1)")

        with st.expander("Download Logs & Expiry Calendar"):
            bmf = _load_json("data/raw/bhavcopy/bhavcopy_manifest.json")
            if isinstance(bmf, dict) and bmf:
                st.write("**NSE Bhavcopy Manifest Status:**", pd.Series([v.get("status") for v in bmf.values()]).value_counts().to_dict())
            dmf = _load_json("data/raw/dhan/download_manifest.json")
            if isinstance(dmf, dict) and dmf.get("entries"):
                st.write("**Dhan 1-Min Manifest Status:**", pd.Series([v.get("status") for v in dmf["entries"].values()]).value_counts().to_dict())
            exps_table = [
                {"Expiry": e.isoformat(), "Weekday": e.strftime("%A"), "Scheduled Lot": calendar.get_lot_size(e)}
                for e in calendar.monthly_expiries_between(date(2024, 7, 1), date(2026, 12, 31))
            ]
            st.dataframe(pd.DataFrame(exps_table), use_container_width=True, hide_index=True)

        st.caption("Disclaimer: Research & historical simulation only. Past or simulated performance does not guarantee future results.")


if __name__ == "__main__":
    main()
