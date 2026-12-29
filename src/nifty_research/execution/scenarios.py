"""Hardened multi-scenario execution model with spread, per-leg slippage, impact, and historical taxes.

DISCLAIMER:
When historical L1/L2 bid-ask quotes are absent (e.g., OHLC bars or EOD Bhavcopy),
every fill is explicitly tagged `execution_data_basis = "ohlc_spread_proxy"`.
OHLC-based backtest outputs MUST NEVER be presented as actual executable bid/ask backtests.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from nifty_research.core.config import ExecutionCostsConfig
from nifty_research.core.enums import Side
from nifty_research.core.models import CostBreakdown
from nifty_research.execution.costs import TransactionCostModel


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    description: str
    data_basis_warning: str
    assumed_half_spread_pct: float = 0.005
    assumed_half_spread_min_points: float = 0.15
    slippage_min_points: float = 0.25
    low_premium_threshold: float = 20.0
    low_premium_pct: float = 0.025
    mid_premium_threshold: float = 100.0
    mid_premium_pct: float = 0.010
    high_premium_pct: float = 0.005
    stop_loss_multiplier: float = 1.5
    per_leg_multiplier: dict[str, float] = Field(
        default_factory=lambda: {"short_ce": 1.0, "short_pe": 1.0, "long_ce": 1.25, "long_pe": 1.25}
    )
    market_impact_coeff: float = 0.005
    tick_size: float = 0.05


class ScenariosFileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenarios: dict[str, ScenarioConfig]


def load_execution_scenarios(
    path: str | Path = "config/execution_scenarios.yaml",
) -> dict[str, ScenarioConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parsed = ScenariosFileConfig.model_validate(raw)
    return parsed.scenarios


class HardenedLegFill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    leg_name: str
    side: Side
    trade_date: date
    quantity: int
    reference_price: float
    fill_price: float
    turnover_inr: float
    half_spread_points: float
    slippage_points: float
    market_impact_points: float
    total_adverse_points: float
    total_adverse_inr: float
    costs: CostBreakdown
    execution_data_basis: str  # "bid_ask_quote" | "ohlc_spread_proxy"


class HardenedExecutionModel:
    """Applies per-leg spread, slippage, optional sqrt market impact, and effective-dated NSE taxes."""

    def __init__(
        self,
        *,
        costs_cfg: ExecutionCostsConfig,
        scenario: ScenarioConfig,
        scenario_name: str,
    ) -> None:
        self.costs_cfg = costs_cfg
        self.scenario = scenario
        self.scenario_name = scenario_name
        self.cost_engine = TransactionCostModel(costs_cfg)

    def _round_tick(self, price: float, *, round_up: bool) -> float:
        tick = self.scenario.tick_size
        if tick <= 0:
            return max(0.05, price)
        scaled = price / tick
        rounded = math.ceil(scaled - 1e-9) if round_up else math.floor(scaled + 1e-9)
        return max(tick, round(rounded * tick, 4))

    def _base_slippage_points(self, ref_px: float) -> float:
        sc = self.scenario
        if ref_px < sc.low_premium_threshold:
            pct = sc.low_premium_pct
        elif ref_px < sc.mid_premium_threshold:
            pct = sc.mid_premium_pct
        else:
            pct = sc.high_premium_pct
        return max(sc.slippage_min_points, ref_px * pct)

    def fill_leg(
        self,
        *,
        leg_name: str,
        side: Side,
        trade_date: date,
        quantity: int,
        reference_price: float,
        bid: float | None = None,
        ask: float | None = None,
        bar_volume: float | None = None,
        is_stop_loss: bool = False,
        is_exercise_settlement: bool = False,
        intrinsic_value: float = 0.0,
    ) -> HardenedLegFill:
        if is_exercise_settlement:
            fill_px = max(0.0, intrinsic_value)
            costs = self.cost_engine.compute_leg_cost(
                trade_date=trade_date,
                side=side,
                fill_price=fill_px,
                quantity=quantity,
                is_exercise_settlement=True,
                intrinsic_value_per_unit=intrinsic_value,
            )
            return HardenedLegFill(
                leg_name=leg_name,
                side=side,
                trade_date=trade_date,
                quantity=quantity,
                reference_price=round(reference_price, 4),
                fill_price=round(fill_px, 4),
                turnover_inr=round(fill_px * quantity, 2),
                half_spread_points=0.0,
                slippage_points=0.0,
                market_impact_points=0.0,
                total_adverse_points=0.0,
                total_adverse_inr=0.0,
                costs=costs,
                execution_data_basis="expiry_intrinsic_settlement",
            )

        sc = self.scenario
        leg_mult = sc.per_leg_multiplier.get(leg_name, 1.0)
        sl_mult = sc.stop_loss_multiplier if is_stop_loss else 1.0

        # 1) Bid-ask spread component (real quote if available, else conservative OHLC proxy)
        if bid is not None and ask is not None and bid > 0 and ask >= bid:
            basis = "bid_ask_quote"
            mid = 0.5 * (bid + ask)
            base_ref = ask if side == Side.BUY else bid
            half_spread = abs(base_ref - mid)
        else:
            basis = "ohlc_spread_proxy"
            base_ref = max(0.05, reference_price)
            half_spread = max(sc.assumed_half_spread_min_points, base_ref * sc.assumed_half_spread_pct) * leg_mult

        # 2) Explicit slippage component (per-leg & SL multiplier)
        slip_pts = self._base_slippage_points(base_ref) * leg_mult * sl_mult

        # 3) Optional square-root market impact proxy (only when bar volume is observed)
        impact_pts = 0.0
        if sc.market_impact_coeff > 0 and bar_volume is not None and bar_volume > 0:
            participation = min(1.0, max(0.0, quantity / bar_volume))
            impact_pts = base_ref * sc.market_impact_coeff * math.sqrt(participation) * sl_mult

        total_extra = (half_spread if basis == "ohlc_spread_proxy" else 0.0) + slip_pts + impact_pts
        if side == Side.BUY:
            fill_px = self._round_tick(base_ref + total_extra, round_up=True)
            total_adverse = max(0.0, fill_px - reference_price)
        else:
            fill_px = self._round_tick(max(sc.tick_size, base_ref - total_extra), round_up=False)
            total_adverse = max(0.0, reference_price - fill_px)

        turnover = fill_px * quantity
        costs = self.cost_engine.compute_leg_cost(
            trade_date=trade_date,
            side=side,
            fill_price=fill_px,
            quantity=quantity,
            is_exercise_settlement=False,
        )
        return HardenedLegFill(
            leg_name=leg_name,
            side=side,
            trade_date=trade_date,
            quantity=quantity,
            reference_price=round(reference_price, 4),
            fill_price=round(fill_px, 4),
            turnover_inr=round(turnover, 2),
            half_spread_points=round(half_spread, 4),
            slippage_points=round(slip_pts, 4),
            market_impact_points=round(impact_pts, 4),
            total_adverse_points=round(total_adverse, 4),
            total_adverse_inr=round(total_adverse * quantity, 2),
            costs=costs,
            execution_data_basis=basis,
        )


def price_trade_under_scenario(
    *,
    trade_legs: list[dict[str, Any]],
    entry_date: date,
    exit_date: date,
    lot_size: int,
    lots: int,
    exit_reason: str,
    model: HardenedExecutionModel,
    exit_spot: float | None = None,
) -> dict[str, Any]:
    """Re-price one 4-leg Iron Condor trade under a specific execution scenario.

    Returns exact gross P&L (unadjusted reference), spread/slippage/impact drag,
    itemized statutory charges, entry/exit turnover, and net P&L.
    """
    qty = lots * lot_size
    is_sl = exit_reason == "STOP_LOSS"
    is_expiry = exit_reason == "EXPIRY_SETTLEMENT"

    ref_gross_pnl = 0.0
    fill_gross_pnl = 0.0
    entry_turnover = 0.0
    exit_turnover = 0.0
    total_adverse_inr = 0.0
    total_costs = CostBreakdown()
    leg_details: list[dict[str, Any]] = []

    for lg in trade_legs:
        lname = lg["leg_name"]
        open_side = Side(lg["opening_side"])
        close_side = Side.BUY if open_side == Side.SELL else Side.SELL
        strike = float(lg["strike"])
        opt_type = str(lg["option_type"]).upper()
        ref_e = float(lg["entry_reference_price"])
        ref_x = float(lg["exit_reference_price"])
        vol_e = lg.get("entry_volume")
        vol_x = lg.get("exit_volume")

        intrinsic = 0.0
        if is_expiry and exit_spot is not None:
            intrinsic = max(0.0, exit_spot - strike) if opt_type == "CE" else max(0.0, strike - exit_spot)

        ef = model.fill_leg(
            leg_name=lname,
            side=open_side,
            trade_date=entry_date,
            quantity=qty,
            reference_price=ref_e,
            bar_volume=vol_e,
            is_stop_loss=False,
        )
        xf = model.fill_leg(
            leg_name=lname,
            side=close_side,
            trade_date=exit_date,
            quantity=qty,
            reference_price=ref_x,
            bar_volume=vol_x,
            is_stop_loss=is_sl,
            is_exercise_settlement=is_expiry,
            intrinsic_value=intrinsic,
        )
        sign = 1.0 if open_side == Side.SELL else -1.0
        ref_gross_pnl += sign * (ref_e - ref_x) * qty
        fill_gross_pnl += sign * (ef.fill_price - xf.fill_price) * qty
        entry_turnover += ef.turnover_inr
        exit_turnover += xf.turnover_inr
        total_adverse_inr += ef.total_adverse_inr + xf.total_adverse_inr
        total_costs = total_costs + ef.costs + xf.costs
        leg_details.append(
            {
                "leg": lname,
                "entry_ref": ref_e,
                "entry_fill": ef.fill_price,
                "exit_ref": ref_x,
                "exit_fill": xf.fill_price,
                "adverse_inr": round(ef.total_adverse_inr + xf.total_adverse_inr, 2),
                "costs_inr": round((ef.costs + xf.costs).total, 2),
            }
        )

    net_pnl = fill_gross_pnl - total_costs.total
    return {
        "scenario": model.scenario_name,
        "execution_data_basis": "ohlc_spread_proxy",
        "entry_turnover_inr": round(entry_turnover, 2),
        "exit_turnover_inr": round(exit_turnover, 2),
        "gross_pnl_ref_inr": round(ref_gross_pnl, 2),
        "spread_slip_impact_inr": round(total_adverse_inr, 2),
        "gross_pnl_after_slip_inr": round(fill_gross_pnl, 2),
        "brokerage_inr": round(total_costs.brokerage, 2),
        "stt_inr": round(total_costs.stt, 2),
        "exchange_txn_inr": round(total_costs.exchange_txn, 2),
        "stamp_duty_inr": round(total_costs.stamp_duty, 2),
        "sebi_turnover_inr": round(total_costs.sebi_turnover, 2),
        "ipft_inr": round(total_costs.ipft, 2),
        "gst_inr": round(total_costs.gst, 2),
        "total_statutory_and_brokerage_inr": round(total_costs.total, 2),
        "total_friction_inr": round(total_adverse_inr + total_costs.total, 2),
        "net_pnl_inr": round(net_pnl, 2),
        "legs": leg_details,
    }
