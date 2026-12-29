from __future__ import annotations

import subprocess
import uuid
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    ExecutionCostsConfig,
    MarketSpecsConfig,
    StrategyConfig,
    config_hash,
)
from nifty_research.core.enums import ExitReason, OptionType, Side, SkipReason
from nifty_research.core.models import (
    BacktestResult,
    CostBreakdown,
    EquityPoint,
    FillLeg,
    FixedContractBar,
    IronCondorPosition,
    OptionContractKey,
    PositionLeg,
    RunManifest,
    SkipEvent,
    TradeRecord,
)
from nifty_research.data.coverage_auditor import (
    AuditThresholds,
    DataCoverageAuditor,
    DataCoverageGateError,
)
from nifty_research.execution.simulator import ExecutionSimulator
from nifty_research.portfolio.sizing import PositionSizer
from nifty_research.strategy.iron_condor import IronCondor45DTE


def _try_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or None
    except Exception:
        return None


def _row_to_bar(row: Any) -> FixedContractBar:
    ts = row.timestamp
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    td = row.trade_date
    if isinstance(td, datetime):
        td = td.date()
    exp = row.expiry_date
    if isinstance(exp, datetime):
        exp = exp.date()
    vendor_iv = None if pd.isna(row.vendor_iv) else float(row.vendor_iv)
    return FixedContractBar(
        timestamp=ts,
        trade_date=td,
        expiry_date=exp,
        strike=float(row.strike),
        option_type=OptionType(str(row.option_type)),
        open=float(row.open),
        high=float(row.high),
        low=float(row.low),
        close=float(row.close),
        volume=float(row.volume),
        oi=float(row.oi),
        spot=float(row.spot),
        vendor_iv=vendor_iv,
        source_relative_strike=str(getattr(row, "source_relative_strike", "")),
        calendar_dte=int(getattr(row, "calendar_dte", 0)),
        quality_flags=str(getattr(row, "quality_flags", "")),
    )


class BacktestEngine:
    """Event-driven options backtester with full trade/skip audit logs and cost modeling."""

    def __init__(
        self,
        *,
        strategy_cfg: StrategyConfig,
        costs_cfg: ExecutionCostsConfig,
        market_specs_cfg: MarketSpecsConfig,
    ) -> None:
        self.strategy_cfg = strategy_cfg
        self.costs_cfg = costs_cfg
        self.market_specs_cfg = market_specs_cfg
        self.calendar = MarketCalendar(market_specs_cfg)
        self.strategy = IronCondor45DTE(strategy_cfg, self.calendar)
        self.executor = ExecutionSimulator(costs_cfg)
        self.sizer = PositionSizer(strategy_cfg.portfolio)

    def run(
        self,
        contracts_df: pd.DataFrame,
        *,
        run_id: str | None = None,
        data_source: str = "reconstructed_parquet",
        notes: str = "",
        enforce_coverage_gate: bool = True,
        coverage_thresholds: AuditThresholds | None = None,
    ) -> BacktestResult:
        if enforce_coverage_gate:
            auditor = DataCoverageAuditor(
                calendar=self.calendar,
                strategy_cfg=self.strategy_cfg,
                thresholds=coverage_thresholds,
            )
            audit_report = auditor.audit(contracts_df)
            if audit_report.verdict != "PASS":
                raise DataCoverageGateError(
                    f"Backtest refused — data coverage gate failed ({audit_report.verdict}): "
                    f"{audit_report.verdict_reason}"
                )

        self.strategy.reset()
        rid = run_id or f"{self.strategy_cfg.strategy_name}_{uuid.uuid4().hex[:8]}"

        cash = float(self.strategy_cfg.portfolio.initial_capital)
        peak_equity = cash
        open_positions: list[IronCondorPosition] = []
        trades: list[TradeRecord] = []
        skips: list[SkipEvent] = []
        equity_curve: list[EquityPoint] = []
        audit_events: list[dict[str, Any]] = []

        if contracts_df.empty:
            manifest = RunManifest(
                run_id=rid,
                created_at_utc=datetime.now(timezone.utc),
                strategy_name=self.strategy_cfg.strategy_name,
                strategy_version=self.strategy_cfg.version,
                config_hash=config_hash(self.strategy_cfg, self.costs_cfg, self.market_specs_cfg),
                git_sha=_try_git_sha(),
                data_source=data_source,
                initial_capital_inr=cash,
                params_json=self.strategy_cfg.model_dump(mode="json"),
                notes=notes or "Empty dataset",
            )
            return BacktestResult(
                manifest=manifest, trades=trades, skips=skips, equity_curve=equity_curve, audit_events=audit_events
            )

        work = contracts_df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"])
        work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
        work["expiry_date"] = pd.to_datetime(work["expiry_date"]).dt.date
        work = work.sort_values(["timestamp", "expiry_date", "option_type", "strike"])

        data_start: date = work["trade_date"].min()
        data_end: date = work["trade_date"].max()

        # Track last known bar per contract for conservative missing-data mark-to-market
        last_known_bars: dict[tuple[date, float, OptionType], FixedContractBar] = {}

        for ts_pd, ts_group in work.groupby("timestamp", sort=True):
            ts = ts_pd.to_pydatetime()
            td = ts.date()

            # Group current timestamp snapshot by expiry_date
            chains_by_expiry: dict[date, list[FixedContractBar]] = {}
            bar_lookup: dict[tuple[date, float, OptionType], FixedContractBar] = {}
            current_spot = 0.0
            for row in ts_group.itertuples(index=False):
                bar = _row_to_bar(row)
                chains_by_expiry.setdefault(bar.expiry_date, []).append(bar)
                key = (bar.expiry_date, round(bar.strike, 2), bar.option_type)
                bar_lookup[key] = bar
                last_known_bars[key] = bar
                if bar.spot > 0:
                    current_spot = bar.spot

            # 1) Evaluate exits on open positions FIRST
            still_open: list[IronCondorPosition] = []
            for pos in open_positions:
                leg_bars: dict[str, FixedContractBar] = {}
                missing_leg = False
                for leg_name, p_leg in pos.legs.items():
                    key = (pos.expiry_date, round(p_leg.contract.strike, 2), p_leg.contract.option_type)
                    bar = bar_lookup.get(key)
                    if bar is None:
                        bar = last_known_bars.get(key)
                        missing_leg = True
                    if bar is not None:
                        leg_bars[leg_name] = bar

                if len(leg_bars) < 4:
                    still_open.append(pos)
                    audit_events.append(
                        {"timestamp": ts.isoformat(), "event": "MISSING_LEG_BAR", "position_id": pos.position_id}
                    )
                    continue

                # Update unrealized MFE / MAE (before closing costs)
                cur_close_cost = (
                    (leg_bars["short_ce"].close + leg_bars["short_pe"].close)
                    - (leg_bars["long_ce"].close + leg_bars["long_pe"].close)
                )
                mtm_pnl_inr = (pos.initial_net_credit_points - cur_close_cost) * pos.quantity
                pos.peak_pnl_inr = max(pos.peak_pnl_inr, mtm_pnl_inr)
                pos.trough_pnl_inr = min(pos.trough_pnl_inr, mtm_pnl_inr)

                exit_reason = self.strategy.evaluate_exit(pos, leg_bars, td, ts)
                if exit_reason is not None and (not missing_leg or exit_reason == ExitReason.EXPIRY_SETTLEMENT):
                    trade, exit_cash_delta = self._close_position(
                        run_id=rid,
                        pos=pos,
                        leg_bars=leg_bars,
                        exit_ts=ts,
                        exit_date=td,
                        exit_spot=current_spot or leg_bars["short_ce"].spot,
                        reason=exit_reason,
                    )
                    cash += exit_cash_delta
                    trades.append(trade)
                    audit_events.append(
                        {
                            "timestamp": ts.isoformat(),
                            "event": "EXIT",
                            "position_id": pos.position_id,
                            "reason": exit_reason.value,
                            "net_pnl_inr": round(trade.net_pnl_inr, 2),
                        }
                    )
                else:
                    still_open.append(pos)

            open_positions = still_open

            # 2) Compute live equity & margin snapshot
            margin_used = sum(p.estimated_margin_inr for p in open_positions)
            unrealized_pnl = 0.0
            for p in open_positions:
                close_cost = 0.0
                for leg_name, p_leg in p.legs.items():
                    key = (p.expiry_date, round(p_leg.contract.strike, 2), p_leg.contract.option_type)
                    bar = bar_lookup.get(key) or last_known_bars.get(key)
                    if bar is None:
                        continue
                    sign = 1.0 if p_leg.side == Side.SELL else -1.0
                    close_cost += sign * bar.close
                # Current liquidation value relative to cash already adjusted for entry credit
                unrealized_pnl += -close_cost * p.quantity
            equity = cash + unrealized_pnl
            peak_equity = max(peak_equity, equity)
            dd_inr = equity - peak_equity
            dd_pct = (dd_inr / peak_equity * 100.0) if peak_equity > 0 else 0.0

            # 3) Evaluate entries for eligible monthly expiries
            for exp_date, chain in sorted(chains_by_expiry.items()):
                if not self.strategy.is_entry_window(td, exp_date, ts):
                    continue

                # Check open position / overlap rule
                if not self.strategy_cfg.entry.allow_overlapping_positions and len(open_positions) >= 1:
                    self.strategy.mark_expiry_processed(exp_date)
                    skips.append(
                        SkipEvent(
                            run_id=rid,
                            timestamp=ts,
                            trade_date=td,
                            expiry_date=exp_date,
                            calendar_dte=self.calendar.calendar_dte(td, exp_date),
                            reason=SkipReason.MAX_OPEN_POSITIONS,
                            detail="Existing open position blocks overlapping entry",
                            spot=current_spot,
                        )
                    )
                    continue
                if len(open_positions) >= self.strategy_cfg.entry.max_open_positions:
                    self.strategy.mark_expiry_processed(exp_date)
                    skips.append(
                        SkipEvent(
                            run_id=rid,
                            timestamp=ts,
                            trade_date=td,
                            expiry_date=exp_date,
                            calendar_dte=self.calendar.calendar_dte(td, exp_date),
                            reason=SkipReason.MAX_OPEN_POSITIONS,
                            detail=f"max_open_positions={self.strategy_cfg.entry.max_open_positions} reached",
                            spot=current_spot,
                        )
                    )
                    continue

                self.strategy.mark_expiry_processed(exp_date)
                selected, skip_reason, detail = self.strategy.select_entry_legs(chain, td, exp_date)
                if selected is None:
                    skips.append(
                        SkipEvent(
                            run_id=rid,
                            timestamp=ts,
                            trade_date=td,
                            expiry_date=exp_date,
                            calendar_dte=self.calendar.calendar_dte(td, exp_date),
                            reason=skip_reason or SkipReason.MISSING_OPTION_CHAIN,
                            detail=detail,
                            spot=current_spot,
                        )
                    )
                    continue

                lot_size = self.calendar.get_lot_size(td)
                # Preview fill prices for 1 lot so sizing uses slippage-adjusted net credit
                preview_fills = self._build_entry_fills(selected, exp_date, td, lots=1, lot_size=lot_size)
                net_credit_pts = self._net_credit_from_fills(preview_fills)
                net_credit_ref = (
                    (selected.short_ce.close + selected.short_pe.close)
                    - (selected.long_ce.close + selected.long_pe.close)
                )
                max_wing = max(
                    selected.long_ce.strike - selected.short_ce.strike,
                    selected.short_pe.strike - selected.long_pe.strike,
                )

                decision = self.sizer.size_iron_condor(
                    available_equity_inr=equity,
                    available_margin_inr=max(0.0, equity - margin_used),
                    lot_size=lot_size,
                    max_wing_width_points=max_wing,
                    initial_net_credit_points=net_credit_pts,
                    stop_loss_credit_multiple=self.strategy_cfg.exits.stop_loss_credit_multiple,
                )

                if not decision.approved:
                    skips.append(
                        SkipEvent(
                            run_id=rid,
                            timestamp=ts,
                            trade_date=td,
                            expiry_date=exp_date,
                            calendar_dte=self.calendar.calendar_dte(td, exp_date),
                            reason=decision.skip_reason or SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT,
                            detail=decision.detail,
                            required_risk_one_lot_inr=decision.risk_per_lot_inr,
                            risk_budget_inr=decision.risk_budget_inr,
                            lot_size=lot_size,
                            spot=selected.short_ce.spot,
                        )
                    )
                    audit_events.append(
                        {
                            "timestamp": ts.isoformat(),
                            "event": "SKIP",
                            "expiry_date": exp_date.isoformat(),
                            "reason": (decision.skip_reason or SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT).value,
                            "detail": decision.detail,
                        }
                    )
                    continue

                fills = self._build_entry_fills(
                    selected, exp_date, td, lots=decision.lots, lot_size=lot_size
                )
                entry_costs = sum((f.costs for f in fills), CostBreakdown())
                entry_slip_inr = sum(f.slippage_inr for f in fills)
                entry_cash_delta = sum(f.gross_cashflow for f in fills) - entry_costs.total
                cash += entry_cash_delta

                legs = {
                    f.leg_name: PositionLeg(
                        leg_name=f.leg_name,
                        contract=f.contract,
                        side=f.side,
                        entry_price=f.fill_price,
                        entry_reference_price=f.reference_price,
                        entry_delta=(
                            selected.short_ce.delta if f.leg_name == "short_ce"
                            else selected.short_pe.delta if f.leg_name == "short_pe"
                            else selected.long_ce.delta if f.leg_name == "long_ce"
                            else selected.long_pe.delta
                        ),
                        entry_iv=(
                            selected.short_ce.computed_iv if f.leg_name == "short_ce"
                            else selected.short_pe.computed_iv if f.leg_name == "short_pe"
                            else selected.long_ce.computed_iv if f.leg_name == "long_ce"
                            else selected.long_pe.computed_iv
                        ),
                    )
                    for f in fills
                }
                pos_id = f"IC_{exp_date.isoformat()}_{uuid.uuid4().hex[:6]}"
                pos = IronCondorPosition(
                    position_id=pos_id,
                    expiry_date=exp_date,
                    entry_timestamp=ts,
                    entry_date=td,
                    entry_calendar_dte=self.calendar.calendar_dte(td, exp_date),
                    entry_spot=selected.short_ce.spot,
                    lots=decision.lots,
                    lot_size=lot_size,
                    legs=legs,
                    entry_fills=fills,
                    initial_net_credit_points=round(net_credit_pts, 4),
                    initial_net_credit_ref_points=round(net_credit_ref, 4),
                    max_expiry_loss_points=round(max(0.0, max_wing - net_credit_pts), 4),
                    planned_expiry_risk_inr=decision.planned_risk_inr,
                    estimated_margin_inr=decision.estimated_margin_total_inr,
                    entry_costs=entry_costs,
                    entry_slippage_inr=round(entry_slip_inr, 2),
                )
                open_positions.append(pos)
                margin_used += pos.estimated_margin_inr
                audit_events.append(
                    {
                        "timestamp": ts.isoformat(),
                        "event": "ENTRY",
                        "position_id": pos_id,
                        "expiry_date": exp_date.isoformat(),
                        "lots": decision.lots,
                        "lot_size": lot_size,
                        "strikes": f"{pos.long_pe_strike}/{pos.short_pe_strike}/{pos.short_ce_strike}/{pos.long_ce_strike}",
                        "net_credit_pts": round(net_credit_pts, 2),
                    }
                )

            # Recompute post-entry equity curve point
            margin_used = sum(p.estimated_margin_inr for p in open_positions)
            unrealized_pnl = 0.0
            for p in open_positions:
                close_cost = 0.0
                for leg_name, p_leg in p.legs.items():
                    key = (p.expiry_date, round(p_leg.contract.strike, 2), p_leg.contract.option_type)
                    bar = bar_lookup.get(key) or last_known_bars.get(key)
                    if bar is None:
                        continue
                    sign = 1.0 if p_leg.side == Side.SELL else -1.0
                    close_cost += sign * bar.close
                unrealized_pnl += -close_cost * p.quantity
            equity = cash + unrealized_pnl
            peak_equity = max(peak_equity, equity)
            dd_inr = equity - peak_equity
            dd_pct = (dd_inr / peak_equity * 100.0) if peak_equity > 0 else 0.0

            equity_curve.append(
                EquityPoint(
                    timestamp=ts,
                    trade_date=td,
                    cash_inr=round(cash, 2),
                    unrealized_pnl_inr=round(unrealized_pnl, 2),
                    equity_inr=round(equity, 2),
                    open_positions=len(open_positions),
                    margin_used_inr=round(margin_used, 2),
                    drawdown_inr=round(dd_inr, 2),
                    drawdown_pct=round(dd_pct, 4),
                )
            )

        # Force-close any position still open at dataset end for clean accounting
        if open_positions:
            last_ts = work["timestamp"].max().to_pydatetime()
            last_td = last_ts.date()
            for pos in open_positions:
                leg_bars = {}
                for leg_name, p_leg in pos.legs.items():
                    key = (pos.expiry_date, round(p_leg.contract.strike, 2), p_leg.contract.option_type)
                    if key in last_known_bars:
                        leg_bars[leg_name] = last_known_bars[key]
                if len(leg_bars) == 4:
                    trade, cash_delta = self._close_position(
                        run_id=rid,
                        pos=pos,
                        leg_bars=leg_bars,
                        exit_ts=last_ts,
                        exit_date=last_td,
                        exit_spot=leg_bars["short_ce"].spot,
                        reason=ExitReason.DATA_END,
                    )
                    cash += cash_delta
                    trades.append(trade)
                    if equity_curve:
                        eq = cash
                        peak_equity = max(peak_equity, eq)
                        equity_curve[-1] = EquityPoint(
                            timestamp=last_ts,
                            trade_date=last_td,
                            cash_inr=round(cash, 2),
                            unrealized_pnl_inr=0.0,
                            equity_inr=round(eq, 2),
                            open_positions=0,
                            margin_used_inr=0.0,
                            drawdown_inr=round(eq - peak_equity, 2),
                            drawdown_pct=round((eq - peak_equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0, 4),
                        )

        manifest = RunManifest(
            run_id=rid,
            created_at_utc=datetime.now(timezone.utc),
            strategy_name=self.strategy_cfg.strategy_name,
            strategy_version=self.strategy_cfg.version,
            config_hash=config_hash(self.strategy_cfg, self.costs_cfg, self.market_specs_cfg),
            git_sha=_try_git_sha(),
            data_source=data_source,
            data_start_date=data_start,
            data_end_date=data_end,
            initial_capital_inr=float(self.strategy_cfg.portfolio.initial_capital),
            params_json=self.strategy_cfg.model_dump(mode="json"),
            notes=notes,
        )
        return BacktestResult(
            manifest=manifest,
            trades=trades,
            skips=skips,
            equity_curve=equity_curve,
            audit_events=audit_events,
        )

    def _build_entry_fills(
        self,
        selected: Any,
        expiry_date: date,
        trade_date: date,
        *,
        lots: int,
        lot_size: int,
    ) -> list[FillLeg]:
        specs = [
            ("short_ce", selected.short_ce, Side.SELL),
            ("long_ce", selected.long_ce, Side.BUY),
            ("short_pe", selected.short_pe, Side.SELL),
            ("long_pe", selected.long_pe, Side.BUY),
        ]
        fills: list[FillLeg] = []
        for leg_name, bar, side in specs:
            contract = OptionContractKey(
                underlying=self.strategy_cfg.underlying,
                expiry_date=expiry_date,
                strike=bar.strike,
                option_type=bar.option_type,
            )
            fills.append(
                self.executor.fill_leg(
                    leg_name=leg_name,
                    contract=contract,
                    side=side,
                    lots=lots,
                    lot_size=lot_size,
                    reference_price=bar.close,
                    trade_date=trade_date,
                    is_stop_loss=False,
                )
            )
        return fills

    @staticmethod
    def _net_credit_from_fills(fills: list[FillLeg]) -> float:
        by_name = {f.leg_name: f.fill_price for f in fills}
        return (by_name["short_ce"] + by_name["short_pe"]) - (by_name["long_ce"] + by_name["long_pe"])

    def _close_position(
        self,
        *,
        run_id: str,
        pos: IronCondorPosition,
        leg_bars: dict[str, FixedContractBar],
        exit_ts: datetime,
        exit_date: date,
        exit_spot: float,
        reason: ExitReason,
    ) -> tuple[TradeRecord, float]:
        is_sl = reason == ExitReason.STOP_LOSS
        is_expiry = reason == ExitReason.EXPIRY_SETTLEMENT
        exit_fills: list[FillLeg] = []
        for leg_name in ("short_ce", "long_ce", "short_pe", "long_pe"):
            p_leg = pos.legs[leg_name]
            close_side = Side.BUY if p_leg.side == Side.SELL else Side.SELL
            exit_fills.append(
                self.executor.fill_leg(
                    leg_name=leg_name,
                    contract=p_leg.contract,
                    side=close_side,
                    lots=pos.lots,
                    lot_size=pos.lot_size,
                    reference_price=leg_bars[leg_name].close,
                    trade_date=exit_date,
                    is_stop_loss=is_sl,
                    is_exercise_settlement=is_expiry,
                    spot_at_expiry=exit_spot if is_expiry else None,
                )
            )

        by_name = {f.leg_name: f.fill_price for f in exit_fills}
        exit_cost_pts = (by_name["short_ce"] + by_name["short_pe"]) - (by_name["long_ce"] + by_name["long_pe"])
        exit_cost_ref_pts = (
            (leg_bars["short_ce"].close + leg_bars["short_pe"].close)
            - (leg_bars["long_ce"].close + leg_bars["long_pe"].close)
        )
        exit_costs = sum((f.costs for f in exit_fills), CostBreakdown())
        exit_slip_inr = sum(f.slippage_inr for f in exit_fills)
        exit_cash_delta = sum(f.gross_cashflow for f in exit_fills) - exit_costs.total

        gross_pnl_inr = (pos.initial_net_credit_points - exit_cost_pts) * pos.quantity
        total_costs_inr = pos.entry_costs.total + exit_costs.total
        total_slip_inr = pos.entry_slippage_inr + exit_slip_inr
        net_pnl_inr = gross_pnl_inr - total_costs_inr

        ret_risk = (net_pnl_inr / pos.planned_expiry_risk_inr * 100.0) if pos.planned_expiry_risk_inr > 0 else 0.0
        ret_margin = (net_pnl_inr / pos.estimated_margin_inr * 100.0) if pos.estimated_margin_inr > 0 else 0.0
        credit_captured = (
            ((pos.initial_net_credit_points - exit_cost_pts) / pos.initial_net_credit_points * 100.0)
            if pos.initial_net_credit_points > 0
            else 0.0
        )

        trade = TradeRecord(
            run_id=run_id,
            position_id=pos.position_id,
            expiry_date=pos.expiry_date,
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
            short_ce_strike=pos.short_ce_strike,
            long_ce_strike=pos.long_ce_strike,
            short_pe_strike=pos.short_pe_strike,
            long_pe_strike=pos.long_pe_strike,
            short_ce_entry_delta=pos.legs["short_ce"].entry_delta,
            short_pe_entry_delta=pos.legs["short_pe"].entry_delta,
            initial_net_credit_points=pos.initial_net_credit_points,
            initial_net_credit_ref_points=pos.initial_net_credit_ref_points,
            exit_cost_to_close_points=round(exit_cost_pts, 4),
            exit_cost_to_close_ref_points=round(exit_cost_ref_pts, 4),
            max_expiry_loss_points=pos.max_expiry_loss_points,
            planned_expiry_risk_inr=pos.planned_expiry_risk_inr,
            estimated_margin_inr=pos.estimated_margin_inr,
            gross_pnl_inr=round(gross_pnl_inr, 2),
            total_costs_inr=round(total_costs_inr, 2),
            total_slippage_inr=round(total_slip_inr, 2),
            net_pnl_inr=round(net_pnl_inr, 2),
            return_on_risk_pct=round(ret_risk, 4),
            return_on_margin_pct=round(ret_margin, 4),
            credit_captured_pct=round(credit_captured, 4),
            exit_reason=reason,
            mfe_inr=round(pos.peak_pnl_inr, 2),
            mae_inr=round(pos.trough_pnl_inr, 2),
        )
        return trade, exit_cash_delta
