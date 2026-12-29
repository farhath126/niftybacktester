from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nifty_research.core.enums import ExitReason, OptionType, Side, SkipReason


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False)


class OptionContractKey(StrictModel):
    underlying: str = "NIFTY"
    expiry_date: date
    strike: float
    option_type: OptionType

    @property
    def symbol(self) -> str:
        strike_str = int(self.strike) if float(self.strike).is_integer() else self.strike
        return f"{self.underlying}_{self.expiry_date.isoformat()}_{strike_str}_{self.option_type.value}"


class NormalizedOptionBar(StrictModel):
    timestamp: datetime
    trade_date: date
    underlying: str = "NIFTY"
    expiry_flag: str = "MONTH"
    expiry_code: int
    expiry_date: date | None = None
    relative_strike: str
    strike: float
    option_type: OptionType
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    oi: float = 0.0
    vendor_iv: float | None = None
    spot: float
    is_valid_ohlc: bool = True
    is_stale: bool = False
    quality_flags: str = ""


class FixedContractBar(StrictModel):
    timestamp: datetime
    trade_date: date
    expiry_date: date
    strike: float
    option_type: OptionType
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    oi: float = 0.0
    spot: float
    vendor_iv: float | None = None
    forward_price: float | None = None
    computed_iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    source_relative_strike: str = ""
    calendar_dte: int = 0
    quality_flags: str = ""


class Greeks(StrictModel):
    price: float
    iv: float | None = None
    delta: float
    gamma: float
    theta: float  # Per calendar day
    vega: float   # Per 1.00 vol point (divide by 100 for 1% vol move)


class CostBreakdown(StrictModel):
    brokerage: float = 0.0
    stt: float = 0.0
    exchange_txn: float = 0.0
    stamp_duty: float = 0.0
    sebi_turnover: float = 0.0
    ipft: float = 0.0
    gst: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.brokerage
            + self.stt
            + self.exchange_txn
            + self.stamp_duty
            + self.sebi_turnover
            + self.ipft
            + self.gst
        )

    def __add__(self, other: "CostBreakdown") -> "CostBreakdown":
        return CostBreakdown(
            brokerage=self.brokerage + other.brokerage,
            stt=self.stt + other.stt,
            exchange_txn=self.exchange_txn + other.exchange_txn,
            stamp_duty=self.stamp_duty + other.stamp_duty,
            sebi_turnover=self.sebi_turnover + other.sebi_turnover,
            ipft=self.ipft + other.ipft,
            gst=self.gst + other.gst,
        )


class FillLeg(StrictModel):
    leg_name: str
    contract: OptionContractKey
    side: Side
    lots: int
    lot_size: int
    reference_price: float
    fill_price: float
    slippage_points: float
    costs: CostBreakdown
    is_exercise_settlement: bool = False

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size

    @property
    def gross_cashflow(self) -> float:
        sign = 1.0 if self.side == Side.SELL else -1.0
        return sign * self.fill_price * self.quantity

    @property
    def slippage_inr(self) -> float:
        return self.slippage_points * self.quantity


class PositionLeg(StrictModel):
    leg_name: str  # short_ce, long_ce, short_pe, long_pe
    contract: OptionContractKey
    side: Side     # Opening side
    entry_price: float
    entry_reference_price: float
    entry_delta: float | None = None
    entry_iv: float | None = None


class IronCondorPosition(StrictModel):
    position_id: str
    expiry_date: date
    entry_timestamp: datetime
    entry_date: date
    entry_calendar_dte: int
    entry_spot: float
    lots: int
    lot_size: int
    legs: dict[str, PositionLeg]
    entry_fills: list[FillLeg]
    initial_net_credit_points: float
    initial_net_credit_ref_points: float
    max_expiry_loss_points: float
    planned_expiry_risk_inr: float
    estimated_margin_inr: float
    entry_costs: CostBreakdown
    entry_slippage_inr: float
    peak_pnl_inr: float = 0.0
    trough_pnl_inr: float = 0.0

    @model_validator(mode="after")
    def _validate_legs(self) -> "IronCondorPosition":
        required = {"short_ce", "long_ce", "short_pe", "long_pe"}
        if set(self.legs.keys()) != required:
            raise ValueError(f"IronCondorPosition requires legs {required}, got {set(self.legs.keys())}")
        return self

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size

    @property
    def short_ce_strike(self) -> float:
        return self.legs["short_ce"].contract.strike

    @property
    def long_ce_strike(self) -> float:
        return self.legs["long_ce"].contract.strike

    @property
    def short_pe_strike(self) -> float:
        return self.legs["short_pe"].contract.strike

    @property
    def long_pe_strike(self) -> float:
        return self.legs["long_pe"].contract.strike

    @property
    def call_wing_width(self) -> float:
        return self.long_ce_strike - self.short_ce_strike

    @property
    def put_wing_width(self) -> float:
        return self.short_pe_strike - self.long_pe_strike

    @property
    def max_wing_width(self) -> float:
        return max(self.call_wing_width, self.put_wing_width)


class TradeRecord(StrictModel):
    run_id: str
    position_id: str
    expiry_date: date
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
    short_ce_strike: float
    long_ce_strike: float
    short_pe_strike: float
    long_pe_strike: float
    short_ce_entry_delta: float | None = None
    short_pe_entry_delta: float | None = None
    initial_net_credit_points: float
    initial_net_credit_ref_points: float
    exit_cost_to_close_points: float
    exit_cost_to_close_ref_points: float
    max_expiry_loss_points: float
    planned_expiry_risk_inr: float
    estimated_margin_inr: float
    gross_pnl_inr: float
    total_costs_inr: float
    total_slippage_inr: float
    net_pnl_inr: float
    return_on_risk_pct: float
    return_on_margin_pct: float
    credit_captured_pct: float
    exit_reason: ExitReason
    mfe_inr: float = 0.0
    mae_inr: float = 0.0
    notes: str = ""


class SkipEvent(StrictModel):
    run_id: str
    timestamp: datetime
    trade_date: date
    expiry_date: date | None = None
    calendar_dte: int | None = None
    reason: SkipReason
    detail: str
    required_risk_one_lot_inr: float | None = None
    risk_budget_inr: float | None = None
    lot_size: int | None = None
    spot: float | None = None


class EquityPoint(StrictModel):
    timestamp: datetime
    trade_date: date
    cash_inr: float
    unrealized_pnl_inr: float
    equity_inr: float
    open_positions: int
    margin_used_inr: float
    drawdown_inr: float
    drawdown_pct: float


class RunManifest(StrictModel):
    run_id: str
    created_at_utc: datetime
    strategy_name: str
    strategy_version: str
    config_hash: str
    git_sha: str | None = None
    data_source: str
    data_start_date: date | None = None
    data_end_date: date | None = None
    initial_capital_inr: float
    params_json: dict[str, Any] = Field(default_factory=dict)
    metrics_json: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class BacktestResult(StrictModel):
    manifest: RunManifest
    trades: list[TradeRecord]
    skips: list[SkipEvent]
    equity_curve: list[EquityPoint]
    audit_events: list[dict[str, Any]] = Field(default_factory=list)
