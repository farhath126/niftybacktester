from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from nifty_research.core.config import ExecutionCostsConfig, LotSizeSchedule, MarketSpecsConfig
from nifty_research.core.enums import OptionType, Side, SlippageMode
from nifty_research.execution.simulator import ExecutionSimulator


class StraddleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Timing
    entry_time_ist: str = "09:20"
    exit_time_ist: str = "15:15"
    entry_fill_basis: Literal["next_bar_open", "bar_close"] = "next_bar_open"
    sl_fill_basis: Literal["bar_close", "next_bar_open", "sl_trigger"] = "bar_close"

    # Stop loss & Target
    sl_mode: Literal["per_leg_pct", "combined_pct", "combined_inr", "none"] = "per_leg_pct"
    leg_sl_pct: float = Field(default=0.20, ge=0.01, le=5.0)
    combined_sl_pct: float = Field(default=0.20, ge=0.01, le=5.0)
    combined_sl_inr: float = Field(default=5000.0, gt=0.0)
    on_single_leg_sl: Literal["exit_both", "keep_other_active", "keep_other_trail_to_cost"] = "exit_both"

    target_mode: Literal[
        "none", "combined_pct", "combined_inr", "running_leg_decay_pct", "per_leg_decay_pct"
    ] = "none"
    combined_target_pct: float = Field(default=0.50, ge=0.01, le=0.99)
    combined_target_inr: float = Field(default=5000.0, gt=0.0)
    leg_tp_decay_pct: float = Field(default=0.80, ge=0.05, le=0.99)

    # Volatility / Day filters (strictly causal — evaluated before/at entry)
    allowed_weekdays: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])  # 0=Mon..4=Fri
    allowed_dtes: list[int] | None = None  # e.g. [0] = expiry day only, [0, 1] = expiry + 1DTE (Thu->Tue aware!)
    max_gap_pct: float | None = None
    max_opening_range_pct: float | None = None
    max_prev_day_range_pct: float | None = None
    max_straddle_premium_pct: float | None = None
    min_straddle_premium_pct: float | None = None
    min_entry_iv: float | None = None  # percentage, e.g. 18.0 means skip IV < 18%
    max_entry_iv: float | None = None  # percentage, e.g. 25.0 means skip IV > 25%

    # Position sizing & lot-size control
    initial_capital_inr: float = Field(default=1_500_000.0, gt=0.0)
    sizing_mode: Literal[
        "historical_lot", "fixed_lots_custom_size", "fixed_quantity", "risk_based"
    ] = "historical_lot"
    fixed_lots: int = Field(default=1, ge=1)
    custom_lot_size: int = Field(default=65, ge=1)
    fixed_quantity: int = Field(default=65, ge=1)
    risk_per_trade_pct: float = Field(default=0.01, gt=0.0, le=0.5)
    skip_if_one_lot_exceeds_budget: bool = True
    use_compounding_equity: bool = True

    # Optional monthly lot scale-up (applies to historical_lot & fixed_lots_custom_size)
    enable_monthly_scale_up: bool = False
    scale_lots_per_month: int = Field(default=2, ge=0, le=100)
    scale_start_mode: Literal["from_beginning", "from_year"] = "from_beginning"
    scale_start_year: int | None = None
    scale_max_lots: int | None = None

    # Execution costs & slippage
    apply_costs: bool = True
    apply_slippage: bool = True
    slippage_points_per_leg: float = Field(default=0.50, ge=0.0, le=20.0)

    # Strike matching
    strike_step: int = Field(default=50, ge=1)
    require_positive_volume: bool = False


def lookup_lot_size(td: date, schedule: list[LotSizeSchedule]) -> int:
    eligible = [item for item in schedule if item.effective_from <= td]
    if not eligible:
        return min(schedule, key=lambda x: x.effective_from).lot_size
    return max(eligible, key=lambda x: x.effective_from).lot_size


@dataclass
class StraddleTradeRecord:
    trade_date: date
    weekday: str
    strike: float
    lots: int
    lot_size: int
    quantity: int
    entry_time_ist: str
    entry_spot: float
    ce_entry_price: float
    pe_entry_price: float
    combined_entry_credit: float
    entry_iv_avg: float | None
    ce_exit_time_ist: str
    ce_exit_price: float
    ce_exit_reason: str
    pe_exit_time_ist: str
    pe_exit_price: float
    pe_exit_reason: str
    overall_exit_reason: str
    gross_pnl_inr: float
    total_slippage_inr: float
    total_costs_inr: float
    net_pnl_inr: float
    mfe_inr: float
    mae_inr: float
    missing_strike_bars: int
    gap_pct: float | None
    opening_range_pct: float | None
    prev_day_range_pct: float | None
    straddle_prem_pct: float
    sl_mode: str
    on_single_leg_sl: str
    capital_after_inr: float = 0.0
    replay: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)


@dataclass
class StraddleSkipRecord:
    trade_date: date
    weekday: str
    reason: str
    detail: str


@dataclass
class StraddleBacktestResult:
    config: StraddleConfig
    trades: list[StraddleTradeRecord] = field(default_factory=list)
    skips: list[StraddleSkipRecord] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict[str, Any] = field(default_factory=dict)


WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def weekly_dte_for_date(td: date) -> int:
    """Return calendar days to current weekly NIFTY expiry (Thursday pre-Sep 2025, Tuesday from Sep 1, 2025)."""
    exp_weekday = 1 if td >= date(2025, 9, 1) else 3
    return (exp_weekday - td.weekday()) % 7


def _normalize_iv_pct(val: float | None) -> float | None:
    if val is None or pd.isna(val) or float(val) <= 0:
        return None
    v = float(val)
    # Dhan returns IV as percentage (e.g., 18.5); guard against fractional form (0.185)
    return v * 100.0 if v < 1.5 else v


def _calc_leg_costs(
    executor: ExecutionSimulator | None,
    *,
    td: date,
    price: float,
    qty: int,
    side: Side,
    apply_costs: bool,
) -> float:
    if not apply_costs or executor is None or qty <= 0 or price <= 0:
        return 0.0
    res = executor.cost_model.compute_leg_cost(
        trade_date=td,
        side=side,
        fill_price=price,
        quantity=qty,
    )
    return float(res.total)


def resolve_scaled_lots(
    cfg: StraddleConfig,
    *,
    td: date,
    anchor_ym: tuple[int, int],
) -> int:
    """Compute effective lot count with optional monthly scale-up."""
    if not cfg.enable_monthly_scale_up or cfg.scale_lots_per_month <= 0:
        return cfg.fixed_lots
    if cfg.scale_start_mode == "from_year" and cfg.scale_start_year is not None:
        start_ym = (int(cfg.scale_start_year), 1)
    else:
        start_ym = anchor_ym
    months_elapsed = (td.year - start_ym[0]) * 12 + (td.month - start_ym[1])
    if months_elapsed < 0:
        return cfg.fixed_lots
    lots = cfg.fixed_lots + months_elapsed * cfg.scale_lots_per_month
    if cfg.scale_max_lots is not None and cfg.scale_max_lots > 0:
        lots = min(lots, cfg.scale_max_lots)
    return lots


def _compute_size(
    cfg: StraddleConfig,
    *,
    td: date,
    equity: float,
    entry_credit: float,
    lot_schedule: list[LotSizeSchedule],
    anchor_ym: tuple[int, int] | None = None,
) -> tuple[int, int, str | None]:
    hist_lot = lookup_lot_size(td, lot_schedule)
    eff_anchor = anchor_ym or (td.year, td.month)
    if cfg.sizing_mode == "historical_lot":
        return resolve_scaled_lots(cfg, td=td, anchor_ym=eff_anchor), hist_lot, None
    if cfg.sizing_mode == "fixed_lots_custom_size":
        return resolve_scaled_lots(cfg, td=td, anchor_ym=eff_anchor), cfg.custom_lot_size, None
    if cfg.sizing_mode == "fixed_quantity":
        return 1, cfg.fixed_quantity, None

    # Risk-based sizing
    lot_size = hist_lot
    budget = equity * cfg.risk_per_trade_pct
    if cfg.sl_mode == "per_leg_pct":
        planned_loss_per_lot = entry_credit * cfg.leg_sl_pct * lot_size
    elif cfg.sl_mode == "combined_pct":
        planned_loss_per_lot = entry_credit * cfg.combined_sl_pct * lot_size
    elif cfg.sl_mode == "combined_inr":
        planned_loss_per_lot = cfg.combined_sl_inr
    else:
        return 1, lot_size, None

    if planned_loss_per_lot <= 0:
        return 0, lot_size, "INVALID_PLANNED_RISK"
    lots = int(budget // planned_loss_per_lot)
    if lots < 1:
        if cfg.skip_if_one_lot_exceeds_budget:
            return (
                0,
                lot_size,
                f"1-lot planned SL risk ₹{planned_loss_per_lot:,.0f} > budget ₹{budget:,.0f}",
            )
        return 1, lot_size, None
    return lots, lot_size, None


def _build_summary(
    cfg: StraddleConfig,
    trades: list[StraddleTradeRecord],
    skips: list[StraddleSkipRecord],
    eq_df: pd.DataFrame,
) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "total_trades": 0,
            "skipped_days": len(skips),
            "gross_pnl_inr": 0.0,
            "total_slippage_inr": 0.0,
            "total_costs_inr": 0.0,
            "net_pnl_inr": 0.0,
            "ending_capital_inr": cfg.initial_capital_inr,
            "return_pct": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_inr": 0.0,
            "avg_winner_inr": 0.0,
            "avg_loser_inr": 0.0,
            "max_win_inr": 0.0,
            "max_loss_inr": 0.0,
            "max_drawdown_inr": 0.0,
            "max_drawdown_pct": 0.0,
        }
    nets = np.array([t.net_pnl_inr for t in trades], dtype=float)
    wins = nets[nets > 0]
    losses = nets[nets <= 0]
    gross_tot = float(sum(t.gross_pnl_inr for t in trades))
    slip_tot = float(sum(t.total_slippage_inr for t in trades))
    cost_tot = float(sum(t.total_costs_inr for t in trades))
    net_tot = float(nets.sum())
    pf = (float(wins.sum()) / abs(float(losses.sum()))) if len(losses) and abs(losses.sum()) > 1e-9 else (
        float("inf") if len(wins) else 0.0
    )
    max_dd_inr = float(eq_df["drawdown_inr"].min()) if not eq_df.empty else 0.0
    max_dd_pct = float(eq_df["drawdown_pct"].min()) if not eq_df.empty else 0.0
    return {
        "total_trades": n,
        "skipped_days": len(skips),
        "gross_pnl_inr": round(gross_tot, 2),
        "total_slippage_inr": round(slip_tot, 2),
        "total_costs_inr": round(cost_tot, 2),
        "net_pnl_inr": round(net_tot, 2),
        "ending_capital_inr": round(cfg.initial_capital_inr + net_tot, 2),
        "return_pct": round(net_tot / cfg.initial_capital_inr * 100.0, 2),
        "win_rate_pct": round(len(wins) / n * 100.0, 1),
        "profit_factor": round(pf, 2) if np.isfinite(pf) else 99.99,
        "expectancy_inr": round(float(nets.mean()), 2),
        "avg_winner_inr": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loser_inr": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "max_win_inr": round(float(nets.max()), 2),
        "max_loss_inr": round(float(nets.min()), 2),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
    }


def run_straddle_backtest(
    bars_df: pd.DataFrame,
    cfg: StraddleConfig,
    costs_cfg: ExecutionCostsConfig,
    market_specs_cfg: MarketSpecsConfig,
    *,
    lot_schedule_override: list[LotSizeSchedule] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> StraddleBacktestResult:
    """Strictly causal 1-minute NIFTY Short Straddle backtester."""
    if bars_df.empty:
        return StraddleBacktestResult(config=cfg, summary=_build_summary(cfg, [], [], pd.DataFrame()))

    lot_schedule = lot_schedule_override or list(market_specs_cfg.lot_size_schedules)
    eff_costs = costs_cfg.model_copy(deep=True)
    # Handle slippage explicitly via cfg.slippage_points_per_leg to avoid double counting
    eff_costs.slippage.mode = SlippageMode.ZERO
    executor = ExecutionSimulator(eff_costs) if cfg.apply_costs else None

    df = bars_df.copy()
    df["trade_date"] = df["trade_date"].astype(str)
    df["time_ist"] = df["time_ist"].astype(str)
    df["option_type"] = df["option_type"].astype(str).str.upper()
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce").round(2)

    all_days = sorted(df["trade_date"].unique().tolist())
    # Precompute daily spot OHLC strictly for causal previous-day reference
    spot_by_day: dict[str, dict[str, float]] = {}
    for td_str, grp in df.groupby("trade_date", sort=True):
        sp = grp.sort_values("epoch_ts")["spot"].dropna()
        sp = sp[sp > 0]
        if not sp.empty:
            spot_by_day[td_str] = {
                "open": float(sp.iloc[0]),
                "high": float(sp.max()),
                "low": float(sp.min()),
                "close": float(sp.iloc[-1]),
            }

    grouped_days = {td_str: grp for td_str, grp in df.groupby("trade_date", sort=True)}
    trades: list[StraddleTradeRecord] = []
    skips: list[StraddleSkipRecord] = []
    equity = float(cfg.initial_capital_inr)
    peak_equity = equity
    eq_rows: list[dict[str, Any]] = []
    slip_pt = float(cfg.slippage_points_per_leg) if cfg.apply_slippage else 0.0
    scale_anchor_ym: tuple[int, int] | None = None

    for idx, td_str in enumerate(all_days):
        td = date.fromisoformat(td_str)
        if start_date and td < start_date:
            continue
        if end_date and td > end_date:
            continue
        wday_name = WEEKDAY_NAMES[td.weekday()]
        if td.weekday() not in cfg.allowed_weekdays:
            skips.append(StraddleSkipRecord(td, wday_name, "WEEKDAY_FILTER", f"{wday_name} excluded"))
            continue
        if cfg.allowed_dtes is not None:
            cur_dte = weekly_dte_for_date(td)
            if cur_dte not in cfg.allowed_dtes:
                skips.append(
                    StraddleSkipRecord(
                        td, wday_name, "DTE_FILTER", f"{cur_dte}DTE not in {cfg.allowed_dtes}"
                    )
                )
                continue

        day_df = grouped_days[td_str]
        # Spot series per minute (deduplicated)
        day_spot = (
            day_df.sort_values("epoch_ts")
            .groupby("time_ist", sort=True)["spot"]
            .first()
            .dropna()
        )
        day_spot = day_spot[day_spot > 0]
        if day_spot.empty or cfg.entry_time_ist not in day_spot.index:
            skips.append(
                StraddleSkipRecord(td, wday_name, "MISSING_ENTRY_TIME", f"No bar at {cfg.entry_time_ist}")
            )
            continue

        # Causal previous-day metrics
        prev_stats = spot_by_day.get(all_days[idx - 1]) if idx > 0 else None
        open_spot_0915 = float(day_spot.iloc[0])
        gap_pct: float | None = None
        prev_range_pct: float | None = None
        if prev_stats and prev_stats["close"] > 0:
            gap_pct = (open_spot_0915 - prev_stats["close"]) / prev_stats["close"] * 100.0
            prev_range_pct = (prev_stats["high"] - prev_stats["low"]) / prev_stats["close"] * 100.0

        pre_entry_spot = day_spot.loc[day_spot.index <= cfg.entry_time_ist]
        opening_range_pct = (
            float((pre_entry_spot.max() - pre_entry_spot.min()) / open_spot_0915 * 100.0)
            if open_spot_0915 > 0 and not pre_entry_spot.empty
            else None
        )

        if cfg.max_gap_pct is not None and gap_pct is not None and abs(gap_pct) > cfg.max_gap_pct:
            skips.append(
                StraddleSkipRecord(
                    td, wday_name, "GAP_FILTER", f"|gap| {abs(gap_pct):.2f}% > {cfg.max_gap_pct:.2f}%"
                )
            )
            continue
        if (
            cfg.max_prev_day_range_pct is not None
            and prev_range_pct is not None
            and prev_range_pct > cfg.max_prev_day_range_pct
        ):
            skips.append(
                StraddleSkipRecord(
                    td,
                    wday_name,
                    "PREV_RANGE_FILTER",
                    f"prev range {prev_range_pct:.2f}% > {cfg.max_prev_day_range_pct:.2f}%",
                )
            )
            continue
        if (
            cfg.max_opening_range_pct is not None
            and opening_range_pct is not None
            and opening_range_pct > cfg.max_opening_range_pct
        ):
            skips.append(
                StraddleSkipRecord(
                    td,
                    wday_name,
                    "OPENING_RANGE_FILTER",
                    f"opening range {opening_range_pct:.2f}% > {cfg.max_opening_range_pct:.2f}%",
                )
            )
            continue

        # Signal spot at entry_time_ist -> ATM strike
        sig_spot = float(day_spot.loc[cfg.entry_time_ist])
        atm_strike = round(round(sig_spot / cfg.strike_step) * cfg.strike_step, 2)

        # Build fast time-indexed lookups for the FIXED ATM strike CE & PE
        ce_df = (
            day_df[(day_df["option_type"] == "CE") & (day_df["strike"] == atm_strike)]
            .sort_values("epoch_ts")
            .drop_duplicates(subset=["time_ist"], keep="first")
            .set_index("time_ist")
        )
        pe_df = (
            day_df[(day_df["option_type"] == "PE") & (day_df["strike"] == atm_strike)]
            .sort_values("epoch_ts")
            .drop_duplicates(subset=["time_ist"], keep="first")
            .set_index("time_ist")
        )
        if ce_df.empty or pe_df.empty or cfg.entry_time_ist not in ce_df.index or cfg.entry_time_ist not in pe_df.index:
            skips.append(
                StraddleSkipRecord(
                    td, wday_name, "MISSING_ATM_STRIKE", f"ATM {atm_strike:.0f} CE/PE absent at {cfg.entry_time_ist}"
                )
            )
            continue

        sig_ce_row = ce_df.loc[cfg.entry_time_ist]
        sig_pe_row = pe_df.loc[cfg.entry_time_ist]
        sig_ce_px = float(sig_ce_row["close"])
        sig_pe_px = float(sig_pe_row["close"])
        if sig_ce_px <= 0 or sig_pe_px <= 0:
            skips.append(StraddleSkipRecord(td, wday_name, "INVALID_SIGNAL_PRICE", "CE/PE close <= 0"))
            continue

        straddle_prem_pct = (sig_ce_px + sig_pe_px) / sig_spot * 100.0
        ce_iv = _normalize_iv_pct(sig_ce_row.get("iv"))
        pe_iv = _normalize_iv_pct(sig_pe_row.get("iv"))
        iv_vals = [x for x in (ce_iv, pe_iv) if x is not None]
        entry_iv_avg = float(np.mean(iv_vals)) if iv_vals else None

        if cfg.max_straddle_premium_pct is not None and straddle_prem_pct > cfg.max_straddle_premium_pct:
            skips.append(
                StraddleSkipRecord(
                    td,
                    wday_name,
                    "STRADDLE_PREM_HIGH",
                    f"prem {straddle_prem_pct:.2f}% > {cfg.max_straddle_premium_pct:.2f}%",
                )
            )
            continue
        if cfg.min_straddle_premium_pct is not None and straddle_prem_pct < cfg.min_straddle_premium_pct:
            skips.append(
                StraddleSkipRecord(
                    td,
                    wday_name,
                    "STRADDLE_PREM_LOW",
                    f"prem {straddle_prem_pct:.2f}% < {cfg.min_straddle_premium_pct:.2f}%",
                )
            )
            continue
        if cfg.min_entry_iv is not None and (entry_iv_avg is None or entry_iv_avg < cfg.min_entry_iv):
            skips.append(
                StraddleSkipRecord(
                    td,
                    wday_name,
                    "IV_LOW_FILTER",
                    f"IV {'NA' if entry_iv_avg is None else f'{entry_iv_avg:.1f}%'} < {cfg.min_entry_iv:.1f}%",
                )
            )
            continue
        if cfg.max_entry_iv is not None and entry_iv_avg is not None and entry_iv_avg > cfg.max_entry_iv:
            skips.append(
                StraddleSkipRecord(
                    td, wday_name, "IV_FILTER", f"IV {entry_iv_avg:.1f}% > {cfg.max_entry_iv:.1f}%"
                )
            )
            continue

        # Entry fill timestamp & prices (strictly causal next_bar_open by default)
        times_all = sorted(day_spot.index.tolist())
        if cfg.entry_fill_basis == "next_bar_open":
            after_sig = [t for t in times_all if cfg.entry_time_ist < t < cfg.exit_time_ist]
            if not after_sig:
                skips.append(StraddleSkipRecord(td, wday_name, "NO_ENTRY_BAR", "No bar after signal"))
                continue
            entry_t = after_sig[0]
            if entry_t not in ce_df.index or entry_t not in pe_df.index:
                skips.append(StraddleSkipRecord(td, wday_name, "INVALID_ENTRY_BAR", f"Missing leg at {entry_t}"))
                continue
            ce_er = ce_df.loc[entry_t]
            pe_er = pe_df.loc[entry_t]
            ce_ref = float(ce_er["open"])
            pe_ref = float(pe_er["open"])
            if cfg.require_positive_volume and (float(ce_er["volume"]) <= 0 or float(pe_er["volume"]) <= 0):
                skips.append(StraddleSkipRecord(td, wday_name, "ZERO_VOL_ENTRY", f"Zero volume at {entry_t}"))
                continue
        else:
            entry_t = cfg.entry_time_ist
            ce_ref = sig_ce_px
            pe_ref = sig_pe_px

        if ce_ref <= 0 or pe_ref <= 0:
            skips.append(StraddleSkipRecord(td, wday_name, "INVALID_ENTRY_PRICE", f"Open <= 0 at {entry_t}"))
            continue

        # Selling short: adverse slippage lowers entry fill price
        ce_fill_in = max(0.05, ce_ref - slip_pt)
        pe_fill_in = max(0.05, pe_ref - slip_pt)
        entry_spot = float(day_spot.loc[entry_t]) if entry_t in day_spot.index else sig_spot
        comb_credit = ce_fill_in + pe_fill_in

        sizing_eq = equity if cfg.use_compounding_equity else float(cfg.initial_capital_inr)
        if scale_anchor_ym is None:
            scale_anchor_ym = (td.year, td.month)
        lots, lot_size, size_err = _compute_size(
            cfg,
            td=td,
            equity=sizing_eq,
            entry_credit=comb_credit,
            lot_schedule=lot_schedule,
            anchor_ym=scale_anchor_ym,
        )
        if lots < 1:
            skips.append(StraddleSkipRecord(td, wday_name, "SIZE_SKIP", size_err or "Zero lots"))
            continue
        qty = lots * lot_size

        # Walk minute-by-minute strictly forward until exit_time_ist
        mon_times = [t for t in times_all if entry_t < t <= cfg.exit_time_ist]
        if not mon_times:
            skips.append(StraddleSkipRecord(td, wday_name, "NO_SESSION_BARS", "No bars between entry and exit"))
            continue

        ce_open = True
        pe_open = True
        ce_sl = ce_fill_in * (1.0 + cfg.leg_sl_pct) if cfg.sl_mode == "per_leg_pct" else None
        pe_sl = pe_fill_in * (1.0 + cfg.leg_sl_pct) if cfg.sl_mode == "per_leg_pct" else None
        use_leg_tp = cfg.target_mode in ("running_leg_decay_pct", "per_leg_decay_pct")
        ce_tp = ce_fill_in * (1.0 - cfg.leg_tp_decay_pct) if use_leg_tp else None
        pe_tp = pe_fill_in * (1.0 - cfg.leg_tp_decay_pct) if use_leg_tp else None

        ce_exit_t = mon_times[-1]
        pe_exit_t = mon_times[-1]
        ce_exit_ref = ce_ref
        pe_exit_ref = pe_ref
        ce_exit_reason = "TIME_EXIT"
        pe_exit_reason = "TIME_EXIT"
        last_valid_ce = ce_ref
        last_valid_pe = pe_ref
        missing_bars = 0

        mfe_inr = 0.0
        mae_inr = 0.0
        pending_ce_sl = False
        pending_pe_sl = False
        pending_ce_tp = False
        pending_pe_tp = False
        pending_comb_reason: str | None = None
        replay_rows: list[dict[str, Any]] = []

        # Include entry bar in replay
        replay_rows.append(
            {
                "time_ist": entry_t,
                "spot": entry_spot,
                "ce": ce_ref,
                "pe": pe_ref,
                "combined": ce_ref + pe_ref,
                "ce_sl": ce_sl,
                "pe_sl": pe_sl,
                "ce_tp": ce_tp if cfg.target_mode == "per_leg_decay_pct" else np.nan,
                "pe_tp": pe_tp if cfg.target_mode == "per_leg_decay_pct" else np.nan,
                "mtm_inr": 0.0,
            }
        )

        for i_bar, t in enumerate(mon_times):
            has_ce = t in ce_df.index
            has_pe = t in pe_df.index
            if not (has_ce and has_pe):
                if (ce_open and not has_ce) or (pe_open and not has_pe):
                    missing_bars += 1

            ce_row = ce_df.loc[t] if has_ce else None
            pe_row = pe_df.loc[t] if has_pe else None
            cur_ce_c = float(ce_row["close"]) if (ce_row is not None and float(ce_row["close"]) > 0) else None
            cur_pe_c = float(pe_row["close"]) if (pe_row is not None and float(pe_row["close"]) > 0) else None
            cur_ce_h = float(ce_row["high"]) if (ce_row is not None and float(ce_row["high"]) > 0) else cur_ce_c
            cur_pe_h = float(pe_row["high"]) if (pe_row is not None and float(pe_row["high"]) > 0) else cur_pe_c
            cur_ce_o = float(ce_row["open"]) if (ce_row is not None and float(ce_row["open"]) > 0) else cur_ce_c
            cur_pe_o = float(pe_row["open"]) if (pe_row is not None and float(pe_row["open"]) > 0) else cur_pe_c

            if cur_ce_c is not None:
                last_valid_ce = cur_ce_c
            if cur_pe_c is not None:
                last_valid_pe = cur_pe_c

            # Fill any pending next-bar-open exits triggered on the previous bar
            if pending_comb_reason is not None:
                if ce_open:
                    ce_exit_t = t
                    ce_exit_ref = cur_ce_o if cur_ce_o is not None else last_valid_ce
                    ce_exit_reason = pending_comb_reason
                    ce_open = False
                if pe_open:
                    pe_exit_t = t
                    pe_exit_ref = cur_pe_o if cur_pe_o is not None else last_valid_pe
                    pe_exit_reason = pending_comb_reason
                    pe_open = False
                break
            if pending_ce_sl and ce_open:
                ce_exit_t = t
                ce_exit_ref = cur_ce_o if cur_ce_o is not None else last_valid_ce
                ce_exit_reason = "LEG_SL"
                ce_open = False
                pending_ce_sl = False
            if pending_pe_sl and pe_open:
                pe_exit_t = t
                pe_exit_ref = cur_pe_o if cur_pe_o is not None else last_valid_pe
                pe_exit_reason = "LEG_SL"
                pe_open = False
                pending_pe_sl = False
            if pending_ce_tp and ce_open:
                ce_exit_t = t
                ce_exit_ref = cur_ce_o if cur_ce_o is not None else last_valid_ce
                ce_exit_reason = "LEG_DECAY_TP"
                ce_open = False
                pending_ce_tp = False
            if pending_pe_tp and pe_open:
                pe_exit_t = t
                pe_exit_ref = cur_pe_o if cur_pe_o is not None else last_valid_pe
                pe_exit_reason = "LEG_DECAY_TP"
                pe_open = False
                pending_pe_tp = False

            # Current mark-to-market using synchronized valid closes (carry last valid only for chart display)
            mark_ce = (ce_exit_ref + slip_pt) if not ce_open else (cur_ce_c if cur_ce_c is not None else last_valid_ce)
            mark_pe = (pe_exit_ref + slip_pt) if not pe_open else (cur_pe_c if cur_pe_c is not None else last_valid_pe)
            mtm_gross = ((ce_fill_in - mark_ce) + (pe_fill_in - mark_pe)) * qty
            if mtm_gross > mfe_inr:
                mfe_inr = mtm_gross
            if mtm_gross < mae_inr:
                mae_inr = mtm_gross

            show_ce_tp = ce_open and use_leg_tp and (cfg.target_mode == "per_leg_decay_pct" or not pe_open)
            show_pe_tp = pe_open and use_leg_tp and (cfg.target_mode == "per_leg_decay_pct" or not ce_open)
            replay_rows.append(
                {
                    "time_ist": t,
                    "spot": float(day_spot.loc[t]) if t in day_spot.index else np.nan,
                    "ce": cur_ce_c if cur_ce_c is not None else np.nan,
                    "pe": cur_pe_c if cur_pe_c is not None else np.nan,
                    "combined": (cur_ce_c + cur_pe_c) if (cur_ce_c is not None and cur_pe_c is not None) else np.nan,
                    "ce_sl": ce_sl if ce_open else np.nan,
                    "pe_sl": pe_sl if pe_open else np.nan,
                    "ce_tp": ce_tp if show_ce_tp else np.nan,
                    "pe_tp": pe_tp if show_pe_tp else np.nan,
                    "mtm_inr": round(mtm_gross, 2),
                }
            )

            is_last_bar = i_bar == len(mon_times) - 1
            if not (ce_open or pe_open):
                break

            # 1. Per-leg SL checks (causal: only if bar actually exists for that leg)
            if cfg.sl_mode == "per_leg_pct":
                ce_hit = ce_open and ce_sl is not None and cur_ce_h is not None and cur_ce_h >= ce_sl
                pe_hit = pe_open and pe_sl is not None and cur_pe_h is not None and cur_pe_h >= pe_sl
                if ce_hit or pe_hit:
                    if cfg.sl_fill_basis == "next_bar_open" and not is_last_bar:
                        if ce_hit and pe_hit:
                            pending_comb_reason = "BOTH_LEG_SL"
                        elif ce_hit and cfg.on_single_leg_sl == "exit_both":
                            pending_comb_reason = "LEG_SL_EXIT_BOTH"
                        elif pe_hit and cfg.on_single_leg_sl == "exit_both":
                            pending_comb_reason = "LEG_SL_EXIT_BOTH"
                        else:
                            if ce_hit:
                                pending_ce_sl = True
                                if cfg.on_single_leg_sl == "keep_other_trail_to_cost" and pe_open:
                                    pe_sl = pe_fill_in
                            if pe_hit:
                                pending_pe_sl = True
                                if cfg.on_single_leg_sl == "keep_other_trail_to_cost" and ce_open:
                                    ce_sl = ce_fill_in
                        continue

                    def _sl_px(sl_lvl: float, o_px: float | None, c_px: float | None) -> float:
                        if cfg.sl_fill_basis == "sl_trigger":
                            base_o = o_px if o_px is not None else sl_lvl
                            return max(base_o, sl_lvl)
                        return c_px if c_px is not None else sl_lvl

                    if ce_hit:
                        ce_exit_t = t
                        ce_exit_ref = _sl_px(ce_sl, cur_ce_o, cur_ce_c)  # type: ignore[arg-type]
                        ce_exit_reason = "LEG_SL" if not pe_hit else "BOTH_LEG_SL"
                        ce_open = False
                    if pe_hit:
                        pe_exit_t = t
                        pe_exit_ref = _sl_px(pe_sl, cur_pe_o, cur_pe_c)  # type: ignore[arg-type]
                        pe_exit_reason = "LEG_SL" if not ce_hit else "BOTH_LEG_SL"
                        pe_open = False

                    if ce_open and not pe_open:
                        if cfg.on_single_leg_sl == "exit_both":
                            ce_exit_t = t
                            ce_exit_ref = cur_ce_c if cur_ce_c is not None else last_valid_ce
                            ce_exit_reason = "OTHER_LEG_SL"
                            ce_open = False
                        elif cfg.on_single_leg_sl == "keep_other_trail_to_cost":
                            ce_sl = ce_fill_in
                    elif pe_open and not ce_open:
                        if cfg.on_single_leg_sl == "exit_both":
                            pe_exit_t = t
                            pe_exit_ref = cur_pe_c if cur_pe_c is not None else last_valid_pe
                            pe_exit_reason = "OTHER_LEG_SL"
                            pe_open = False
                        elif cfg.on_single_leg_sl == "keep_other_trail_to_cost":
                            pe_sl = pe_fill_in

                    if not (ce_open or pe_open):
                        break

            # 1b. Running-leg / per-leg decay profit target (conservative bar_close trigger)
            if use_leg_tp and (ce_open or pe_open):
                ce_tp_eligible = ce_open and ce_tp is not None and (
                    cfg.target_mode == "per_leg_decay_pct" or not pe_open
                )
                pe_tp_eligible = pe_open and pe_tp is not None and (
                    cfg.target_mode == "per_leg_decay_pct" or not ce_open
                )
                ce_tp_hit = ce_tp_eligible and cur_ce_c is not None and cur_ce_c <= ce_tp  # type: ignore[operator]
                pe_tp_hit = pe_tp_eligible and cur_pe_c is not None and cur_pe_c <= pe_tp  # type: ignore[operator]
                if ce_tp_hit or pe_tp_hit:
                    if cfg.sl_fill_basis == "next_bar_open" and not is_last_bar:
                        if ce_tp_hit:
                            pending_ce_tp = True
                        if pe_tp_hit:
                            pending_pe_tp = True
                        continue
                    if ce_tp_hit:
                        ce_exit_t = t
                        ce_exit_ref = cur_ce_c  # type: ignore[assignment]
                        ce_exit_reason = "LEG_DECAY_TP"
                        ce_open = False
                    if pe_tp_hit:
                        pe_exit_t = t
                        pe_exit_ref = cur_pe_c  # type: ignore[assignment]
                        pe_exit_reason = "LEG_DECAY_TP"
                        pe_open = False
                    if not (ce_open or pe_open):
                        break

            # 2. Combined SL & Target checks (require synchronized bars for open legs)
            if (ce_open and pe_open) and (cur_ce_c is not None and cur_pe_c is not None):
                comb_now = cur_ce_c + cur_pe_c
                trig_reason: str | None = None
                if cfg.sl_mode == "combined_pct" and comb_now >= comb_credit * (1.0 + cfg.combined_sl_pct):
                    trig_reason = "COMBINED_SL_PCT"
                elif cfg.sl_mode == "combined_inr" and mtm_gross <= -cfg.combined_sl_inr:
                    trig_reason = "COMBINED_SL_INR"
                elif cfg.target_mode == "combined_pct" and comb_now <= comb_credit * (1.0 - cfg.combined_target_pct):
                    trig_reason = "COMBINED_TARGET_PCT"
                elif cfg.target_mode == "combined_inr" and mtm_gross >= cfg.combined_target_inr:
                    trig_reason = "COMBINED_TARGET_INR"

                if trig_reason is not None:
                    if cfg.sl_fill_basis == "next_bar_open" and not is_last_bar:
                        pending_comb_reason = trig_reason
                        continue
                    ce_exit_t = t
                    pe_exit_t = t
                    ce_exit_ref = cur_ce_c
                    pe_exit_ref = cur_pe_c
                    ce_exit_reason = trig_reason
                    pe_exit_reason = trig_reason
                    ce_open = False
                    pe_open = False
                    break

            # 3. Time exit
            if is_last_bar:
                if ce_open:
                    ce_exit_t = t
                    ce_exit_ref = cur_ce_c if cur_ce_c is not None else last_valid_ce
                    ce_exit_reason = "TIME_EXIT"
                    ce_open = False
                if pe_open:
                    pe_exit_t = t
                    pe_exit_ref = cur_pe_c if cur_pe_c is not None else last_valid_pe
                    pe_exit_reason = "TIME_EXIT"
                    pe_open = False

        # Finalize fills with adverse buyback slippage
        ce_fill_out = ce_exit_ref + slip_pt
        pe_fill_out = pe_exit_ref + slip_pt
        gross_no_slip = ((ce_ref - ce_exit_ref) + (pe_ref - pe_exit_ref)) * qty
        total_slip_inr = 4.0 * slip_pt * qty
        gross_after_slip = gross_no_slip - total_slip_inr

        costs_tot = (
            _calc_leg_costs(executor, td=td, price=ce_fill_in, qty=qty, side=Side.SELL, apply_costs=cfg.apply_costs)
            + _calc_leg_costs(executor, td=td, price=pe_fill_in, qty=qty, side=Side.SELL, apply_costs=cfg.apply_costs)
            + _calc_leg_costs(executor, td=td, price=ce_fill_out, qty=qty, side=Side.BUY, apply_costs=cfg.apply_costs)
            + _calc_leg_costs(executor, td=td, price=pe_fill_out, qty=qty, side=Side.BUY, apply_costs=cfg.apply_costs)
        )
        net_pnl = gross_after_slip - costs_tot
        equity += net_pnl
        if equity > peak_equity:
            peak_equity = equity
        dd_inr = equity - peak_equity
        dd_pct = (dd_inr / peak_equity * 100.0) if peak_equity > 0 else 0.0

        if ce_exit_reason == pe_exit_reason:
            overall_reason = ce_exit_reason
        else:
            overall_reason = f"CE:{ce_exit_reason}|PE:{pe_exit_reason}"

        trades.append(
            StraddleTradeRecord(
                trade_date=td,
                weekday=wday_name,
                strike=atm_strike,
                lots=lots,
                lot_size=lot_size,
                quantity=qty,
                entry_time_ist=entry_t,
                entry_spot=round(entry_spot, 2),
                ce_entry_price=round(ce_fill_in, 2),
                pe_entry_price=round(pe_fill_in, 2),
                combined_entry_credit=round(comb_credit, 2),
                entry_iv_avg=round(entry_iv_avg, 2) if entry_iv_avg is not None else None,
                ce_exit_time_ist=ce_exit_t,
                ce_exit_price=round(ce_fill_out, 2),
                ce_exit_reason=ce_exit_reason,
                pe_exit_time_ist=pe_exit_t,
                pe_exit_price=round(pe_fill_out, 2),
                pe_exit_reason=pe_exit_reason,
                overall_exit_reason=overall_reason,
                gross_pnl_inr=round(gross_no_slip, 2),
                total_slippage_inr=round(total_slip_inr, 2),
                total_costs_inr=round(costs_tot, 2),
                net_pnl_inr=round(net_pnl, 2),
                mfe_inr=round(mfe_inr, 2),
                mae_inr=round(mae_inr, 2),
                missing_strike_bars=missing_bars,
                gap_pct=round(gap_pct, 2) if gap_pct is not None else None,
                opening_range_pct=round(opening_range_pct, 2) if opening_range_pct is not None else None,
                prev_day_range_pct=round(prev_range_pct, 2) if prev_range_pct is not None else None,
                straddle_prem_pct=round(straddle_prem_pct, 2),
                sl_mode=cfg.sl_mode,
                on_single_leg_sl=cfg.on_single_leg_sl,
                capital_after_inr=round(equity, 2),
                replay=pd.DataFrame(replay_rows),
            )
        )
        eq_rows.append(
            {
                "trade_date": td,
                "equity_inr": round(equity, 2),
                "net_pnl_inr": round(net_pnl, 2),
                "drawdown_inr": round(dd_inr, 2),
                "drawdown_pct": round(dd_pct, 2),
                "lot_size": lot_size,
                "quantity": qty,
            }
        )

    eq_df = pd.DataFrame(eq_rows)
    return StraddleBacktestResult(
        config=cfg,
        trades=trades,
        skips=skips,
        equity_curve=eq_df,
        summary=_build_summary(cfg, trades, skips, eq_df),
    )
