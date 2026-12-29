"""Portfolio-level risk management enforcing strict v1 capital-preservation invariants.

Invariants enforced:
- Starting capital default: ₹15,00,000.
- Max planned expiry risk per position: 0.5% of capital (₹7,500).
- One-lot risk > budget -> SKIP (never rounds up to 1 lot).
- NO automatic increase in risk after a losing trade.
- NO martingale sizing (risk budget can never exceed initial/equity baseline * max_pct).
- NO averaging down into an already-open expiry.
- NO overlapping positions unless `allow_overlapping_positions=True` in config.
"""

from __future__ import annotations

import math
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict

from nifty_research.core.enums import SkipReason


class PortfolioRiskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_capital_inr: float = 1_500_000.0
    max_expiry_risk_pct: float = 0.005  # 0.5% = ₹7,500
    allow_overlapping_positions: bool = False
    max_open_positions: int = 1
    skip_if_one_lot_exceeds_budget: bool = True
    # Explicitly forbidden flags kept typed for auditability (cannot be enabled accidentally)
    allow_martingale: bool = False
    allow_averaging_down: bool = False
    increase_risk_after_loss: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.allow_martingale:
            raise ValueError("Martingale sizing is prohibited by portfolio risk policy.")
        if self.allow_averaging_down:
            raise ValueError("Averaging down is prohibited by portfolio risk policy.")
        if self.increase_risk_after_loss:
            raise ValueError("Increasing risk after losing trades is prohibited by portfolio risk policy.")


class RiskCheckAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: str
    expiry_date: str
    approved: bool
    lots: int
    lot_size: int
    equity_inr: float
    risk_budget_inr: float
    risk_per_lot_inr: float
    planned_risk_inr: float
    open_positions: int
    previous_trade_pnl_inr: float | None = None
    rejection_reason: str | None = None
    detail: str = ""


class PortfolioRiskManager:
    """Stateless-policy, stateful-exposure portfolio risk gate."""

    def __init__(self, config: PortfolioRiskConfig | None = None) -> None:
        self.config = config or PortfolioRiskConfig()
        self.last_realized_pnl_inr: float | None = None
        self._high_water_budget_cap: float = (
            self.config.initial_capital_inr * self.config.max_expiry_risk_pct
        )

    def record_closed_trade_pnl(self, net_pnl_inr: float) -> None:
        self.last_realized_pnl_inr = float(net_pnl_inr)

    def evaluate_entry(
        self,
        *,
        timestamp: datetime,
        expiry_date: date,
        current_equity_inr: float,
        open_expiries: list[date],
        lot_size: int,
        max_wing_width_points: float,
        net_credit_points: float,
    ) -> RiskCheckAudit:
        cfg = self.config
        n_open = len(open_expiries)

        def _deny(reason: str, detail: str, *, budget: float = 0.0, risk_one: float = 0.0) -> RiskCheckAudit:
            return RiskCheckAudit(
                timestamp=timestamp.isoformat(),
                expiry_date=expiry_date.isoformat(),
                approved=False,
                lots=0,
                lot_size=lot_size,
                equity_inr=round(current_equity_inr, 2),
                risk_budget_inr=round(budget, 2),
                risk_per_lot_inr=round(risk_one, 2),
                planned_risk_inr=0.0,
                open_positions=n_open,
                previous_trade_pnl_inr=self.last_realized_pnl_inr,
                rejection_reason=reason,
                detail=detail,
            )

        # 1) No averaging down into an already-open expiry
        if expiry_date in open_expiries:
            return _deny(
                "AVERAGING_DOWN_BLOCKED",
                f"Expiry {expiry_date} already has an open position; averaging down is forbidden",
            )

        # 2) No overlapping positions unless explicitly enabled in config
        if not cfg.allow_overlapping_positions and n_open >= 1:
            return _deny(
                "OVERLAPPING_POSITION_BLOCKED",
                f"{n_open} open position(s) active and allow_overlapping_positions=False",
            )
        if n_open >= cfg.max_open_positions:
            return _deny(
                SkipReason.MAX_OPEN_POSITIONS.value,
                f"Open positions ({n_open}) >= max_open_positions ({cfg.max_open_positions})",
            )

        if net_credit_points <= 0:
            return _deny(
                SkipReason.NON_POSITIVE_NET_CREDIT.value,
                f"Net credit must be positive, got {net_credit_points:.2f} pts",
            )

        # 3) Anti-martingale budget: strictly proportional to current equity, never boosted after losses
        raw_budget = max(0.0, current_equity_inr * cfg.max_expiry_risk_pct)
        if self.last_realized_pnl_inr is not None and self.last_realized_pnl_inr < 0:
            # Cap budget so it can NEVER rise relative to the prior cap after a losing trade
            risk_budget = min(raw_budget, self._high_water_budget_cap)
        else:
            risk_budget = raw_budget
            self._high_water_budget_cap = risk_budget

        max_expiry_loss_pts = max(0.0, max_wing_width_points - net_credit_points)
        risk_per_lot = max_expiry_loss_pts * lot_size
        if risk_per_lot <= 0:
            return _deny("INVALID_RISK_PER_LOT", "Computed expiry risk per lot <= 0", budget=risk_budget)

        lots = math.floor(risk_budget / risk_per_lot)
        if lots < 1:
            return _deny(
                SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT.value,
                f"1 lot ({lot_size} units) max expiry risk ₹{risk_per_lot:,.2f} "
                f"exceeds budget ₹{risk_budget:,.2f} ({cfg.max_expiry_risk_pct*100:.2f}% of ₹{current_equity_inr:,.0f})",
                budget=risk_budget,
                risk_one=risk_per_lot,
            )

        return RiskCheckAudit(
            timestamp=timestamp.isoformat(),
            expiry_date=expiry_date.isoformat(),
            approved=True,
            lots=lots,
            lot_size=lot_size,
            equity_inr=round(current_equity_inr, 2),
            risk_budget_inr=round(risk_budget, 2),
            risk_per_lot_inr=round(risk_per_lot, 2),
            planned_risk_inr=round(lots * risk_per_lot, 2),
            open_positions=n_open,
            previous_trade_pnl_inr=self.last_realized_pnl_inr,
        )
