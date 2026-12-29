from __future__ import annotations

import math
from dataclasses import dataclass

from nifty_research.core.config import PortfolioConfig
from nifty_research.core.enums import RiskBasis, SkipReason


@dataclass(frozen=True)
class SizingDecision:
    approved: bool
    lots: int
    lot_size: int
    risk_budget_inr: float
    risk_per_lot_inr: float
    planned_risk_inr: float
    estimated_margin_per_lot_inr: float
    estimated_margin_total_inr: float
    skip_reason: SkipReason | None = None
    detail: str = ""


class PositionSizer:
    """Enforces per-position risk budget and conservative margin caps.

    Under v1 defaults (`risk_basis = expiry_wing_loss`, `max_expiry_risk_pct = 0.005`,
    `skip_if_one_lot_exceeds_budget = true`), any trade where 1 lot's max expiry loss
    exceeds 0.5% of capital is explicitly skipped and audited.
    """

    def __init__(self, config: PortfolioConfig) -> None:
        self.config = config

    def size_iron_condor(
        self,
        *,
        available_equity_inr: float,
        available_margin_inr: float,
        lot_size: int,
        max_wing_width_points: float,
        initial_net_credit_points: float,
        stop_loss_credit_multiple: float,
    ) -> SizingDecision:
        if initial_net_credit_points <= 0:
            return SizingDecision(
                approved=False,
                lots=0,
                lot_size=lot_size,
                risk_budget_inr=0.0,
                risk_per_lot_inr=0.0,
                planned_risk_inr=0.0,
                estimated_margin_per_lot_inr=0.0,
                estimated_margin_total_inr=0.0,
                skip_reason=SkipReason.NON_POSITIVE_NET_CREDIT,
                detail=f"Net credit after entry slippage must be positive, got {initial_net_credit_points:.2f} pts",
            )

        capital_base = available_equity_inr if self.config.use_available_equity_for_sizing else self.config.initial_capital
        risk_budget = max(0.0, capital_base * self.config.max_expiry_risk_pct)

        max_expiry_loss_pts = max(0.0, max_wing_width_points - initial_net_credit_points)
        if self.config.risk_basis == RiskBasis.STOP_LOSS_RISK:
            # Planned loss if closed at stop_loss_credit_multiple * initial_net_credit
            risk_pts_per_unit = min(
                max_expiry_loss_pts,
                (stop_loss_credit_multiple - 1.0) * initial_net_credit_points,
            )
        else:
            risk_pts_per_unit = max_expiry_loss_pts

        risk_per_lot = risk_pts_per_unit * lot_size
        margin_per_lot = (
            max_expiry_loss_pts * lot_size * self.config.estimated_margin_pct_of_max_loss
            + self.config.fixed_margin_per_lot_buffer
        )

        if risk_per_lot <= 0:
            return SizingDecision(
                approved=False,
                lots=0,
                lot_size=lot_size,
                risk_budget_inr=risk_budget,
                risk_per_lot_inr=0.0,
                planned_risk_inr=0.0,
                estimated_margin_per_lot_inr=margin_per_lot,
                estimated_margin_total_inr=0.0,
                skip_reason=SkipReason.INVALID_GREEKS,
                detail="Computed risk per lot is non-positive",
            )

        lots_by_risk = math.floor(risk_budget / risk_per_lot)
        if lots_by_risk < 1:
            if self.config.skip_if_one_lot_exceeds_budget:
                return SizingDecision(
                    approved=False,
                    lots=0,
                    lot_size=lot_size,
                    risk_budget_inr=round(risk_budget, 2),
                    risk_per_lot_inr=round(risk_per_lot, 2),
                    planned_risk_inr=0.0,
                    estimated_margin_per_lot_inr=round(margin_per_lot, 2),
                    estimated_margin_total_inr=0.0,
                    skip_reason=SkipReason.RISK_BUDGET_EXCEEDED_ONE_LOT,
                    detail=(
                        f"1 lot ({lot_size} units) requires ₹{risk_per_lot:,.2f} risk "
                        f"({risk_pts_per_unit:.2f} pts) > budget ₹{risk_budget:,.2f} "
                        f"({self.config.max_expiry_risk_pct*100:.2f}% of ₹{capital_base:,.0f}, "
                        f"basis={self.config.risk_basis.value})"
                    ),
                )
            lots_by_risk = 1

        lots_by_margin = math.floor(available_margin_inr / margin_per_lot) if margin_per_lot > 0 else lots_by_risk
        if lots_by_margin < 1:
            return SizingDecision(
                approved=False,
                lots=0,
                lot_size=lot_size,
                risk_budget_inr=round(risk_budget, 2),
                risk_per_lot_inr=round(risk_per_lot, 2),
                planned_risk_inr=0.0,
                estimated_margin_per_lot_inr=round(margin_per_lot, 2),
                estimated_margin_total_inr=0.0,
                skip_reason=SkipReason.INSUFFICIENT_CAPITAL_MARGIN,
                detail=(
                    f"1 lot estimated margin ₹{margin_per_lot:,.2f} exceeds "
                    f"available ₹{available_margin_inr:,.2f}"
                ),
            )

        lots = min(lots_by_risk, lots_by_margin)
        return SizingDecision(
            approved=True,
            lots=lots,
            lot_size=lot_size,
            risk_budget_inr=round(risk_budget, 2),
            risk_per_lot_inr=round(risk_per_lot, 2),
            planned_risk_inr=round(lots * risk_per_lot, 2),
            estimated_margin_per_lot_inr=round(margin_per_lot, 2),
            estimated_margin_total_inr=round(lots * margin_per_lot, 2),
        )
