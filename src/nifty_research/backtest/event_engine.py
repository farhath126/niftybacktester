"""Event-driven NIFTY 45-DTE Iron Condor backtester with strict anti-lookahead rules.

OHLC-only & Execution-Realism Limitations (explicitly documented):
1. Signal generation at bar `t` uses ONLY information available at bar `t` (close, spot,
   model-calculated Greeks). Orders are NEVER filled at bar `t`'s close.
2. Pending entry orders execute on the **next synchronized bar `t+1`** where ALL FOUR
   legs exist with valid positive `open` prices (filled at `open` + adverse slippage + costs).
   If any leg is missing or `open <= 0` on `t+1`, the order is cancelled (no invented fills).
3. Exit trigger sequencing on OHLC-only bars:
   - `worst_cost_to_close = (short_ce.high + short_pe.high) - (long_ce.low + long_pe.low)`
   - `best_cost_to_close  = (short_ce.low + short_pe.low) - (long_ce.high + long_pe.high)`
   - If **both** stop-loss (`>= 2× credit`) and profit-target (`<= 0.5× credit`) are touched
     within the SAME candle, the engine **always resolves to STOP_LOSS** (adverse outcome)
     and records `same_bar_tp_sl_conflict = True`.
   - For stop-loss / profit-target / time-exit fills, bar `close` is used only when the
     exit executes on a close-checked candle (or conservative threshold/worst-case fill on
     intrabar OHLC trigger). Exact sequence inside a candle cannot be known without tick/1s data.
4. No live order placement exists anywhere in this module.
5. No parameter optimization is performed here.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import ExecutionCostsConfig, MarketSpecsConfig, StrategyConfig
from nifty_research.core.enums import ExitReason, OptionType, Side, SkipReason
from nifty_research.core.models import CostBreakdown, EquityPoint, FillLeg, OptionContractKey
from nifty_research.execution.simulator import ExecutionSimulator
from nifty_research.portfolio.sizing import PositionSizer
from nifty_research.pricing.ic_constructor import (
    ICConstructionConfig,
    ICEntryAuditRecord,
    IronCondorConstructor,
)
from nifty_research.pricing.european_greeks import PricingAssumptions


class PendingEntryOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    signal_timestamp: datetime
    expiry_date: date
    short_ce_strike: float
    long_ce_strike: float
    short_pe_strike: float
    long_pe_strike: float
    signal_net_credit_points: float
    signal_audit: ICEntryAuditRecord


class LegAccountingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    leg_name: str
    contract_key: str
    option_type: str
    opening_side: str
    strike: float
    quantity: int = 0
    signal_date: date | None = None
    signal_price: float | None = None
    entry_date: date | None = None
    entry_reference_price: float
    entry_fill_price: float
    entry_volume: float | None = None
    entry_slippage_points: float
    entry_costs_inr: float
    exit_trigger_date: date | None = None
    exit_trigger_price: float | None = None
    exit_date: date | None = None
    exit_reference_price: float
    exit_fill_price: float
    exit_volume: float | None = None
    exit_slippage_points: float
    exit_costs_inr: float
    gross_pnl_inr: float
    net_pnl_inr: float


class EventTradeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position_id: str
    expiry_date: date
    signal_timestamp: datetime
    entry_timestamp: datetime
    exit_timestamp: datetime
    entry_date: date
    exit_date: date
    entry_calendar_dte: int
    exit_calendar_dte: int
    holding_calendar_days: int
    entry_spot: float
    exit_spot: float
    lots: int
    lot_size: int
    lot_size_source: str
    entry_credit_ref_points: float
    entry_credit_fill_points: float
    exit_cost_ref_points: float
    exit_cost_fill_points: float
    max_expiry_loss_points: float
    planned_expiry_risk_inr: float
    entry_cashflow_net_inr: float
    exit_cashflow_net_inr: float
    gross_pnl_inr: float
    total_costs_inr: float
    total_slippage_inr: float
    net_pnl_inr: float
    exit_reason: ExitReason
    same_bar_tp_sl_conflict: bool = False
    mfe_inr: float = 0.0
    mae_inr: float = 0.0
    legs: list[LegAccountingRecord] = Field(default_factory=list)


class EventSkipRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    expiry_date: date | None = None
    reason: str
    detail: str
    lot_size: int | None = None
    required_risk_one_lot_inr: float | None = None
    risk_budget_inr: float | None = None


@dataclass
class _OpenIC:
    position_id: str
    expiry_date: date
    signal_timestamp: datetime
    entry_timestamp: datetime
    entry_date: date
    entry_calendar_dte: int
    entry_spot: float
    lots: int
    lot_size: int
    lot_size_source: str
    entry_fills: dict[str, FillLeg]
    entry_credit_ref_points: float
    entry_credit_fill_points: float
    max_expiry_loss_points: float
    planned_expiry_risk_inr: float
    entry_costs: CostBreakdown
    entry_cashflow_net_inr: float
    estimated_margin_inr: float
    signal_leg_prices: dict[str, float] = field(default_factory=dict)
    entry_leg_volumes: dict[str, float] = field(default_factory=dict)
    mfe_inr: float = 0.0
    mae_inr: float = 0.0
    stale_mark_bars: int = 0


@dataclass
class EventBacktestResult:
    initial_capital_inr: float
    final_cash_inr: float
    final_equity_inr: float
    realized_pnl_inr: float
    unrealized_pnl_inr: float
    trades: list[EventTradeRecord] = field(default_factory=list)
    skips: list[EventSkipRecord] = field(default_factory=list)
    entry_audits: list[ICEntryAuditRecord] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    audit_events: list[dict[str, Any]] = field(default_factory=list)
    ohlc_limitation_note: str = (
        "OHLC-only simulation: intrabar TP/SL sequence is unobservable; "
        "simultaneous TP and SL touches in the same candle always resolve adversely to STOP_LOSS."
    )


class EventDrivenICBacktester:
    """Strictly causal event-driven backtester for NIFTY 45-DTE Iron Condors."""

    def __init__(
        self,
        *,
        strategy_cfg: StrategyConfig,
        costs_cfg: ExecutionCostsConfig,
        market_specs_cfg: MarketSpecsConfig,
        construction_cfg: ICConstructionConfig | None = None,
        trigger_basis: str = "synchronized_close",
        require_positive_volume_for_fill: bool = True,
        apply_slippage: bool = True,
    ) -> None:
        if trigger_basis not in ("synchronized_close", "ohlc_extremes"):
            raise ValueError(f"Unsupported trigger_basis: {trigger_basis!r}")
        self.strategy_cfg = strategy_cfg
        self.trigger_basis = trigger_basis
        self.require_positive_volume_for_fill = require_positive_volume_for_fill
        self.apply_slippage = apply_slippage
        effective_costs = costs_cfg.model_copy(deep=True)
        if not apply_slippage:
            from nifty_research.core.enums import SlippageMode
            effective_costs.slippage.mode = SlippageMode.ZERO
        self.costs_cfg = effective_costs
        self.calendar = MarketCalendar(market_specs_cfg)
        self.executor = ExecutionSimulator(effective_costs)
        self.sizer = PositionSizer(strategy_cfg.portfolio)
        self.construction_cfg = construction_cfg or ICConstructionConfig(
            short_delta=abs(strategy_cfg.legs.short_ce_delta),
            delta_tolerance=strategy_cfg.legs.min_delta_tolerance,
            wing_width_points=strategy_cfg.legs.long_ce_wing_points,
            strike_step=int(strategy_cfg.legs.strike_step),
            min_option_premium=strategy_cfg.legs.min_option_price,
            pricing=PricingAssumptions(
                model="black76",
                risk_free_rate=strategy_cfg.pricing.risk_free_rate,
                dividend_yield=strategy_cfg.pricing.dividend_yield,
                use_put_call_parity_forward=strategy_cfg.pricing.use_put_call_parity_forward,
                min_iv=strategy_cfg.pricing.min_iv,
                max_iv=strategy_cfg.pricing.max_iv,
            ),
        )
        self.constructor = IronCondorConstructor(self.construction_cfg)

    def _resolve_lot_size(self, td: date, snap_df: pd.DataFrame) -> tuple[int, str]:
        if "lot_size_master" in snap_df.columns:
            vals = pd.to_numeric(snap_df["lot_size_master"], errors="coerce").dropna()
            vals = vals[vals > 0]
            if not vals.empty:
                return int(vals.mode().iloc[0]), "bhavcopy_master"
        return self.calendar.get_lot_size(td), "calendar_schedule"

    @staticmethod
    def _valid_bar_price(row: Any, field: str) -> float | None:
        val = getattr(row, field, None)
        if val is None or pd.isna(val) or float(val) <= 0:
            return None
        return float(val)

    @staticmethod
    def _get_synchronized_legs(
        bar_map: dict[tuple[date, float, str], Any],
        expiry: date,
        strikes: dict[str, tuple[float, str]],
    ) -> dict[str, Any] | None:
        found: dict[str, Any] = {}
        for leg_name, (strike, opt) in strikes.items():
            row = bar_map.get((expiry, round(strike, 2), opt))
            if row is None:
                return None
            found[leg_name] = row
        return found

    def run(self, contracts_df: pd.DataFrame) -> EventBacktestResult:
        init_cap = float(self.strategy_cfg.portfolio.initial_capital)
        cash = init_cap
        peak_equity = init_cap

        pending_orders: list[PendingEntryOrder] = []
        open_positions: list[_OpenIC] = []
        processed_expiries: set[date] = set()
        trades: list[EventTradeRecord] = []
        skips: list[EventSkipRecord] = []
        entry_audits: list[ICEntryAuditRecord] = []
        equity_curve: list[EquityPoint] = []
        audit_events: list[dict[str, Any]] = []

        if contracts_df.empty:
            return EventBacktestResult(init_cap, cash, cash, 0.0, 0.0)

        work = contracts_df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"])
        work["trade_date"] = pd.to_datetime(work["timestamp"]).dt.date
        work["expiry_date"] = pd.to_datetime(work["expiry_date"]).dt.date
        work["option_type"] = work["option_type"].astype(str).str.upper()
        work = work.sort_values(["timestamp", "expiry_date", "option_type", "strike"])

        last_known_close: dict[tuple[date, float, str], float] = {}

        for ts_pd, ts_group in work.groupby("timestamp", sort=True):
            ts = ts_pd.to_pydatetime()
            td = ts.date()

            bar_map: dict[tuple[date, float, str], Any] = {}
            chains_by_exp: dict[date, pd.DataFrame] = {}
            for exp_val, exp_grp in ts_group.groupby("expiry_date", sort=True):
                chains_by_exp[exp_val] = exp_grp
                for row in exp_grp.itertuples(index=False):
                    key = (exp_val, round(float(row.strike), 2), str(row.option_type))
                    bar_map[key] = row
                    c_px = self._valid_bar_price(row, "close")
                    if c_px is not None:
                        last_known_close[key] = c_px

            # 1) EXECUTE PENDING ENTRY ORDERS using THIS bar's OPEN (next bar after signal!)
            remaining_pending: list[PendingEntryOrder] = []
            for order in pending_orders:
                if td >= order.expiry_date:
                    skips.append(
                        EventSkipRecord(
                            timestamp=ts, expiry_date=order.expiry_date,
                            reason="PENDING_ORDER_EXPIRED",
                            detail="Order reached expiry before executable next bar",
                        )
                    )
                    continue
                if len(open_positions) >= self.strategy_cfg.entry.max_open_positions:
                    skips.append(
                        EventSkipRecord(
                            timestamp=ts, expiry_date=order.expiry_date,
                            reason=SkipReason.MAX_OPEN_POSITIONS.value,
                            detail="Max open positions reached before next-bar fill",
                        )
                    )
                    continue

                strikes_map = {
                    "short_ce": (order.short_ce_strike, "CE"),
                    "long_ce": (order.long_ce_strike, "CE"),
                    "short_pe": (order.short_pe_strike, "PE"),
                    "long_pe": (order.long_pe_strike, "PE"),
                }
                leg_rows = self._get_synchronized_legs(bar_map, order.expiry_date, strikes_map)
                if leg_rows is None:
                    skips.append(
                        EventSkipRecord(
                            timestamp=ts, expiry_date=order.expiry_date,
                            reason="MISSING_NEXT_BAR_FILL",
                            detail="One or more legs missing at next executable bar; no invented fill",
                        )
                    )
                    audit_events.append({"ts": ts.isoformat(), "event": "PENDING_CANCELLED_MISSING_LEG", "order_id": order.order_id})
                    continue

                open_prices: dict[str, float] = {}
                entry_volumes: dict[str, float] = {}
                invalid_open = False
                zero_vol_entry = False
                for lname, lrow in leg_rows.items():
                    opx = self._valid_bar_price(lrow, "open")
                    vol = float(getattr(lrow, "volume", 0.0) or 0.0)
                    entry_volumes[lname] = vol
                    if opx is None:
                        invalid_open = True
                        break
                    if self.require_positive_volume_for_fill and vol <= 0:
                        zero_vol_entry = True
                        break
                    open_prices[lname] = opx
                if invalid_open or zero_vol_entry:
                    reason = "ZERO_VOLUME_NEXT_BAR_FILL" if zero_vol_entry else "INVALID_NEXT_BAR_OPEN"
                    detail = (
                        "One or more legs have volume==0 on next executable bar; no fill allowed"
                        if zero_vol_entry
                        else "One or more legs have zero/missing OPEN on next executable bar; no invented fill"
                    )
                    skips.append(
                        EventSkipRecord(
                            timestamp=ts, expiry_date=order.expiry_date,
                            reason=reason,
                            detail=detail,
                        )
                    )
                    audit_events.append({"ts": ts.isoformat(), "event": f"PENDING_CANCELLED_{reason}", "order_id": order.order_id})
                    continue

                lot_size, lot_src = self._resolve_lot_size(td, chains_by_exp[order.expiry_date])
                # Preview 1-lot slippage-adjusted entry fills for exact risk sizing
                preview = self._fill_all_four(
                    order.expiry_date, strikes_map, open_prices, td, lots=1, lot_size=lot_size, is_entry=True
                )
                net_credit_fill = (preview["short_ce"].fill_price + preview["short_pe"].fill_price) - (
                    preview["long_ce"].fill_price + preview["long_pe"].fill_price
                )
                net_credit_ref = (open_prices["short_ce"] + open_prices["short_pe"]) - (
                    open_prices["long_ce"] + open_prices["long_pe"]
                )
                max_wing = max(order.long_ce_strike - order.short_ce_strike, order.short_pe_strike - order.long_pe_strike)

                unrealized_now = self._compute_unrealized_pnl(open_positions, bar_map, last_known_close)
                margin_used = sum(p.estimated_margin_inr for p in open_positions)
                equity_now = cash + unrealized_now

                sizing = self.sizer.size_iron_condor(
                    available_equity_inr=equity_now,
                    available_margin_inr=max(0.0, equity_now - margin_used),
                    lot_size=lot_size,
                    max_wing_width_points=max_wing,
                    initial_net_credit_points=net_credit_fill,
                    stop_loss_credit_multiple=self.strategy_cfg.exits.stop_loss_credit_multiple,
                )
                if not sizing.approved:
                    skips.append(
                        EventSkipRecord(
                            timestamp=ts, expiry_date=order.expiry_date,
                            reason=(sizing.skip_reason or SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT).value,
                            detail=sizing.detail,
                            lot_size=lot_size,
                            required_risk_one_lot_inr=sizing.risk_per_lot_inr,
                            risk_budget_inr=sizing.risk_budget_inr,
                        )
                    )
                    audit_events.append({"ts": ts.isoformat(), "event": "ENTRY_SKIPPED_RISK", "order_id": order.order_id, "detail": sizing.detail})
                    continue

                fills = self._fill_all_four(
                    order.expiry_date, strikes_map, open_prices, td, lots=sizing.lots, lot_size=lot_size, is_entry=True
                )
                entry_costs = sum((f.costs for f in fills.values()), CostBreakdown())
                entry_cash_delta = sum(f.gross_cashflow for f in fills.values()) - entry_costs.total
                cash += entry_cash_delta
                entry_spot = float(leg_rows["short_ce"].spot)
                pos_id = f"IC_{order.expiry_date.isoformat()}_{uuid.uuid4().hex[:6]}"
                pos = _OpenIC(
                    position_id=pos_id,
                    expiry_date=order.expiry_date,
                    signal_timestamp=order.signal_timestamp,
                    entry_timestamp=ts,
                    entry_date=td,
                    entry_calendar_dte=self.calendar.calendar_dte(td, order.expiry_date),
                    entry_spot=entry_spot,
                    lots=sizing.lots,
                    lot_size=lot_size,
                    lot_size_source=lot_src,
                    entry_fills=fills,
                    entry_credit_ref_points=round(net_credit_ref, 4),
                    entry_credit_fill_points=round(net_credit_fill, 4),
                    max_expiry_loss_points=round(max(0.0, max_wing - net_credit_fill), 4),
                    planned_expiry_risk_inr=sizing.planned_risk_inr,
                    entry_costs=entry_costs,
                    entry_cashflow_net_inr=round(entry_cash_delta, 2),
                    estimated_margin_inr=sizing.estimated_margin_total_inr,
                    signal_leg_prices={lg.leg_name: lg.premium for lg in order.signal_audit.legs},
                    entry_leg_volumes=entry_volumes,
                )
                open_positions.append(pos)
                audit_events.append(
                    {
                        "ts": ts.isoformat(),
                        "event": "ENTRY_FILL",
                        "position_id": pos_id,
                        "signal_ts": order.signal_timestamp.isoformat(),
                        "fill_price_basis": "next_bar_open",
                        "lots": sizing.lots,
                        "lot_size": lot_size,
                        "lot_size_source": lot_src,
                        "net_credit_fill_pts": round(net_credit_fill, 4),
                        "entry_cashflow_net_inr": round(entry_cash_delta, 2),
                    }
                )
            pending_orders = remaining_pending

            # 2) EVALUATE EXITS on open positions (strictly synchronized 4-leg timestamps)
            still_open: list[_OpenIC] = []
            for pos in open_positions:
                strikes_map = {
                    lname: (f.contract.strike, f.contract.option_type.value)
                    for lname, f in pos.entry_fills.items()
                }
                leg_rows = self._get_synchronized_legs(bar_map, pos.expiry_date, strikes_map)

                # Expiry settlement (even if one far wing had no trade, settle all 4 to actual intrinsic!)
                if td >= pos.expiry_date:
                    spot_exp = None
                    if leg_rows:
                        spot_exp = float(next(iter(leg_rows.values())).spot)
                    elif pos.expiry_date in chains_by_exp:
                        sp_s = pd.to_numeric(chains_by_exp[pos.expiry_date]["spot"], errors="coerce").dropna()
                        if not sp_s.empty:
                            spot_exp = float(sp_s.median())
                    if spot_exp is not None and spot_exp > 0:
                        trade, exit_cash = self._close_ic(
                            pos, strikes_map, {}, td, ts, spot_exp,
                            ExitReason.EXPIRY_SETTLEMENT, same_bar_conflict=False,
                        )
                        cash += exit_cash
                        trades.append(trade)
                        audit_events.append({"ts": ts.isoformat(), "event": "EXPIRY_SETTLEMENT", "position_id": pos.position_id, "net_pnl_inr": trade.net_pnl_inr})
                        continue
                    still_open.append(pos)
                    continue

                if leg_rows is None:
                    pos.stale_mark_bars += 1
                    audit_events.append({"ts": ts.isoformat(), "event": "UNSYNCHRONIZED_BAR_HOLD", "position_id": pos.position_id})
                    still_open.append(pos)
                    continue

                # Validate close prices exist (and volume > 0 when required) on all 4 legs
                close_pxs: dict[str, float] = {}
                high_pxs: dict[str, float] = {}
                low_pxs: dict[str, float] = {}
                exit_vols: dict[str, float] = {}
                valid_all = True
                zero_vol_exit = False
                for lname, lrow in leg_rows.items():
                    cp = self._valid_bar_price(lrow, "close")
                    hp = self._valid_bar_price(lrow, "high") or cp
                    lp = self._valid_bar_price(lrow, "low") or cp
                    vol = float(getattr(lrow, "volume", 0.0) or 0.0)
                    exit_vols[lname] = vol
                    if cp is None or hp is None or lp is None:
                        valid_all = False
                        break
                    if self.require_positive_volume_for_fill and vol <= 0:
                        zero_vol_exit = True
                    close_pxs[lname] = cp
                    high_pxs[lname] = hp
                    low_pxs[lname] = lp
                if not valid_all:
                    pos.stale_mark_bars += 1
                    still_open.append(pos)
                    continue

                qty = pos.lots * pos.lot_size
                close_cost = (close_pxs["short_ce"] + close_pxs["short_pe"]) - (close_pxs["long_ce"] + close_pxs["long_pe"])
                worst_cost = (high_pxs["short_ce"] + high_pxs["short_pe"]) - (low_pxs["long_ce"] + low_pxs["long_pe"])
                best_cost = (low_pxs["short_ce"] + low_pxs["short_pe"]) - (high_pxs["long_ce"] + high_pxs["long_pe"])

                # Update MAE / MFE (using synchronized close; include OHLC extremes only in extremes mode)
                mtm_pnl_close = (pos.entry_credit_fill_points - close_cost) * qty
                if self.trigger_basis == "ohlc_extremes":
                    mtm_pnl_best = (pos.entry_credit_fill_points - best_cost) * qty
                    mtm_pnl_worst = (pos.entry_credit_fill_points - worst_cost) * qty
                    pos.mfe_inr = max(pos.mfe_inr, mtm_pnl_close, mtm_pnl_best)
                    pos.mae_inr = min(pos.mae_inr, mtm_pnl_close, mtm_pnl_worst)
                else:
                    pos.mfe_inr = max(pos.mfe_inr, mtm_pnl_close)
                    pos.mae_inr = min(pos.mae_inr, mtm_pnl_close)

                # Profit target & stop loss ALWAYS computed from ACTUAL FILLED CREDIT
                tp_thr = pos.entry_credit_fill_points * (1.0 - self.strategy_cfg.exits.profit_target_credit_pct)
                sl_thr = pos.entry_credit_fill_points * self.strategy_cfg.exits.stop_loss_credit_multiple

                if self.trigger_basis == "ohlc_extremes":
                    sl_touched = worst_cost >= sl_thr
                    tp_touched = best_cost <= tp_thr
                else:
                    # Default safe rule for multi-leg OHLC bars: NEVER combine non-simultaneous
                    # high/low across 4 separate options into a phantom spread price!
                    sl_touched = close_cost >= sl_thr
                    tp_touched = close_cost <= tp_thr
                same_bar_conflict = sl_touched and tp_touched

                cal_dte = self.calendar.calendar_dte(td, pos.expiry_date)
                exit_reason: ExitReason | None = None
                if same_bar_conflict:
                    exit_reason = ExitReason.STOP_LOSS
                elif sl_touched:
                    exit_reason = ExitReason.STOP_LOSS
                elif tp_touched:
                    exit_reason = ExitReason.PROFIT_TARGET
                elif cal_dte <= self.strategy_cfg.exits.time_exit_calendar_dte:
                    exit_reason = ExitReason.TIME_EXIT

                if exit_reason is not None and zero_vol_exit:
                    # Do NOT fill any leg on a zero-volume bar — defer exit & audit explicitly
                    pos.stale_mark_bars += 1
                    audit_events.append(
                        {
                            "ts": ts.isoformat(),
                            "event": "EXIT_DEFERRED_ZERO_VOLUME",
                            "position_id": pos.position_id,
                            "triggered_reason": exit_reason.value,
                            "volumes": exit_vols,
                        }
                    )
                    still_open.append(pos)
                elif exit_reason is not None:
                    exit_spot = float(leg_rows["short_ce"].spot)
                    trade, exit_cash = self._close_ic(
                        pos, strikes_map, close_pxs, td, ts, exit_spot,
                        exit_reason, same_bar_conflict=same_bar_conflict,
                        exit_volumes=exit_vols,
                        exit_trigger_date=td,
                        exit_trigger_prices=close_pxs,
                    )
                    cash += exit_cash
                    trades.append(trade)
                    audit_events.append(
                        {
                            "ts": ts.isoformat(),
                            "event": "EXIT_FILL",
                            "position_id": pos.position_id,
                            "reason": exit_reason.value,
                            "same_bar_tp_sl_conflict": same_bar_conflict,
                            "net_pnl_inr": trade.net_pnl_inr,
                        }
                    )
                else:
                    still_open.append(pos)
            open_positions = still_open

            # 3) GENERATE ENTRY SIGNALS (queued for NEXT bar's OPEN — zero lookahead!)
            for exp_date, exp_df in sorted(chains_by_exp.items()):
                if exp_date in processed_expiries:
                    continue
                target_entry = self.calendar.select_entry_date(
                    exp_date,
                    self.strategy_cfg.entry.target_calendar_dte,
                    self.strategy_cfg.entry.dte_fallback,
                )
                if td != target_entry:
                    continue
                if self.strategy_cfg.entry.entry_time_ist and ts.strftime("%H:%M") != self.strategy_cfg.entry.entry_time_ist:
                    continue

                processed_expiries.add(exp_date)
                audit = self.constructor.construct(exp_df, entry_timestamp=ts, expiry_date=exp_date)
                entry_audits.append(audit)
                if not audit.eligible:
                    skips.append(
                        EventSkipRecord(
                            timestamp=ts, expiry_date=exp_date,
                            reason=audit.rejection_reason or "INELIGIBLE",
                            detail=audit.rejection_detail,
                        )
                    )
                    continue

                assert (
                    audit.short_ce_strike is not None
                    and audit.long_ce_strike is not None
                    and audit.short_pe_strike is not None
                    and audit.long_pe_strike is not None
                )
                pending_orders.append(
                    PendingEntryOrder(
                        order_id=f"ORD_{exp_date.isoformat()}_{uuid.uuid4().hex[:6]}",
                        signal_timestamp=ts,
                        expiry_date=exp_date,
                        short_ce_strike=audit.short_ce_strike,
                        long_ce_strike=audit.long_ce_strike,
                        short_pe_strike=audit.short_pe_strike,
                        long_pe_strike=audit.long_pe_strike,
                        signal_net_credit_points=audit.net_credit_points or 0.0,
                        signal_audit=audit,
                    )
                )
                audit_events.append({"ts": ts.isoformat(), "event": "ENTRY_SIGNAL_QUEUED", "expiry": exp_date.isoformat()})

            # 4) Portfolio equity & drawdown snapshot
            unrealized = self._compute_unrealized_pnl(open_positions, bar_map, last_known_close)
            equity = cash + unrealized
            peak_equity = max(peak_equity, equity)
            dd_inr = equity - peak_equity
            dd_pct = (dd_inr / peak_equity * 100.0) if peak_equity > 0 else 0.0
            equity_curve.append(
                EquityPoint(
                    timestamp=ts,
                    trade_date=td,
                    cash_inr=round(cash, 2),
                    unrealized_pnl_inr=round(unrealized, 2),
                    equity_inr=round(equity, 2),
                    open_positions=len(open_positions),
                    margin_used_inr=round(sum(p.estimated_margin_inr for p in open_positions), 2),
                    drawdown_inr=round(dd_inr, 2),
                    drawdown_pct=round(dd_pct, 4),
                )
            )

        realized_pnl = sum(t.net_pnl_inr for t in trades)
        final_unrealized = equity_curve[-1].unrealized_pnl_inr if equity_curve else 0.0
        return EventBacktestResult(
            initial_capital_inr=init_cap,
            final_cash_inr=round(cash, 2),
            final_equity_inr=round(cash + final_unrealized, 2),
            realized_pnl_inr=round(realized_pnl, 2),
            unrealized_pnl_inr=round(final_unrealized, 2),
            trades=trades,
            skips=skips,
            entry_audits=entry_audits,
            equity_curve=equity_curve,
            audit_events=audit_events,
        )

    def _fill_all_four(
        self,
        expiry_date: date,
        strikes_map: dict[str, tuple[float, str]],
        ref_prices: dict[str, float],
        trade_date: date,
        *,
        lots: int,
        lot_size: int,
        is_entry: bool,
        is_stop_loss: bool = False,
        is_expiry: bool = False,
        spot_at_expiry: float | None = None,
    ) -> dict[str, FillLeg]:
        fills: dict[str, FillLeg] = {}
        for lname in ("short_ce", "long_ce", "short_pe", "long_pe"):
            strike, opt_str = strikes_map[lname]
            open_side = Side.SELL if lname.startswith("short") else Side.BUY
            side = open_side if is_entry else (Side.BUY if open_side == Side.SELL else Side.SELL)
            contract = OptionContractKey(
                underlying=self.strategy_cfg.underlying,
                expiry_date=expiry_date,
                strike=strike,
                option_type=OptionType(opt_str),
            )
            fills[lname] = self.executor.fill_leg(
                leg_name=lname,
                contract=contract,
                side=side,
                lots=lots,
                lot_size=lot_size,
                reference_price=ref_prices.get(lname, 0.0),
                trade_date=trade_date,
                is_stop_loss=is_stop_loss,
                is_exercise_settlement=is_expiry,
                spot_at_expiry=spot_at_expiry,
            )
        return fills

    def _compute_unrealized_pnl(
        self,
        open_positions: list[_OpenIC],
        bar_map: dict[tuple[date, float, str], Any],
        last_known_close: dict[tuple[date, float, str], float],
    ) -> float:
        total = 0.0
        for p in open_positions:
            qty = p.lots * p.lot_size
            liqd_cost = 0.0
            for lname, efill in p.entry_fills.items():
                key = (p.expiry_date, round(efill.contract.strike, 2), efill.contract.option_type.value)
                row = bar_map.get(key)
                px = self._valid_bar_price(row, "close") if row is not None else None
                if px is None:
                    px = last_known_close.get(key, efill.fill_price)
                sign = 1.0 if efill.side == Side.SELL else -1.0
                liqd_cost += sign * px
            # Cash already reflects entry credit; unrealized liability is negative liquidation cost
            total += -liqd_cost * qty
        return total

    def _close_ic(
        self,
        pos: _OpenIC,
        strikes_map: dict[str, tuple[float, str]],
        exit_ref_prices: dict[str, float],
        exit_date: date,
        exit_ts: datetime,
        exit_spot: float,
        reason: ExitReason,
        *,
        same_bar_conflict: bool,
        exit_volumes: dict[str, float] | None = None,
        exit_trigger_date: date | None = None,
        exit_trigger_prices: dict[str, float] | None = None,
    ) -> tuple[EventTradeRecord, float]:
        is_expiry = reason == ExitReason.EXPIRY_SETTLEMENT
        exit_fills = self._fill_all_four(
            pos.expiry_date,
            strikes_map,
            exit_ref_prices,
            exit_date,
            lots=pos.lots,
            lot_size=pos.lot_size,
            is_entry=False,
            is_stop_loss=(reason == ExitReason.STOP_LOSS),
            is_expiry=is_expiry,
            spot_at_expiry=exit_spot if is_expiry else None,
        )
        exit_costs = sum((f.costs for f in exit_fills.values()), CostBreakdown())
        exit_cash_delta = sum(f.gross_cashflow for f in exit_fills.values()) - exit_costs.total

        qty = pos.lots * pos.lot_size
        exit_cost_fill = (exit_fills["short_ce"].fill_price + exit_fills["short_pe"].fill_price) - (
            exit_fills["long_ce"].fill_price + exit_fills["long_pe"].fill_price
        )
        exit_cost_ref = (
            (exit_ref_prices.get("short_ce", exit_fills["short_ce"].fill_price)
             + exit_ref_prices.get("short_pe", exit_fills["short_pe"].fill_price))
            - (exit_ref_prices.get("long_ce", exit_fills["long_ce"].fill_price)
               + exit_ref_prices.get("long_pe", exit_fills["long_pe"].fill_price))
        )

        leg_records: list[LegAccountingRecord] = []
        total_slip_inr = 0.0
        for lname in ("short_ce", "long_ce", "short_pe", "long_pe"):
            ef = pos.entry_fills[lname]
            xf = exit_fills[lname]
            leg_gross = ef.gross_cashflow + xf.gross_cashflow
            leg_costs = ef.costs.total + xf.costs.total
            total_slip_inr += ef.slippage_inr + xf.slippage_inr
            leg_records.append(
                LegAccountingRecord(
                    leg_name=lname,
                    contract_key=ef.contract.symbol,
                    option_type=ef.contract.option_type.value,
                    opening_side=ef.side.value,
                    strike=ef.contract.strike,
                    quantity=qty,
                    signal_date=pos.signal_timestamp.date(),
                    signal_price=pos.signal_leg_prices.get(lname),
                    entry_date=pos.entry_date,
                    entry_reference_price=ef.reference_price,
                    entry_fill_price=ef.fill_price,
                    entry_volume=pos.entry_leg_volumes.get(lname),
                    entry_slippage_points=ef.slippage_points,
                    entry_costs_inr=round(ef.costs.total, 4),
                    exit_trigger_date=exit_trigger_date or exit_date,
                    exit_trigger_price=(exit_trigger_prices or {}).get(lname, xf.reference_price),
                    exit_date=exit_date,
                    exit_reference_price=xf.reference_price,
                    exit_fill_price=xf.fill_price,
                    exit_volume=(exit_volumes or {}).get(lname),
                    exit_slippage_points=xf.slippage_points,
                    exit_costs_inr=round(xf.costs.total, 4),
                    gross_pnl_inr=round(leg_gross, 2),
                    net_pnl_inr=round(leg_gross - leg_costs, 2),
                )
            )

        gross_pnl = (pos.entry_credit_fill_points - exit_cost_fill) * qty
        total_costs = pos.entry_costs.total + exit_costs.total
        net_pnl = pos.entry_cashflow_net_inr + exit_cash_delta

        trade = EventTradeRecord(
            position_id=pos.position_id,
            expiry_date=pos.expiry_date,
            signal_timestamp=pos.signal_timestamp,
            entry_timestamp=pos.entry_timestamp,
            exit_timestamp=exit_ts,
            entry_date=pos.entry_date,
            exit_date=exit_date,
            entry_calendar_dte=pos.entry_calendar_dte,
            exit_calendar_dte=self.calendar.calendar_dte(exit_date, pos.expiry_date),
            holding_calendar_days=(exit_date - pos.entry_date).days,
            entry_spot=pos.entry_spot,
            exit_spot=exit_spot,
            lots=pos.lots,
            lot_size=pos.lot_size,
            lot_size_source=pos.lot_size_source,
            entry_credit_ref_points=pos.entry_credit_ref_points,
            entry_credit_fill_points=pos.entry_credit_fill_points,
            exit_cost_ref_points=round(exit_cost_ref, 4),
            exit_cost_fill_points=round(exit_cost_fill, 4),
            max_expiry_loss_points=pos.max_expiry_loss_points,
            planned_expiry_risk_inr=pos.planned_expiry_risk_inr,
            entry_cashflow_net_inr=pos.entry_cashflow_net_inr,
            exit_cashflow_net_inr=round(exit_cash_delta, 2),
            gross_pnl_inr=round(gross_pnl, 2),
            total_costs_inr=round(total_costs, 2),
            total_slippage_inr=round(total_slip_inr, 2),
            net_pnl_inr=round(net_pnl, 2),
            exit_reason=reason,
            same_bar_tp_sl_conflict=same_bar_conflict,
            mfe_inr=round(pos.mfe_inr, 2),
            mae_inr=round(pos.mae_inr, 2),
            legs=leg_records,
        )
        return trade, exit_cash_delta
