from __future__ import annotations

from datetime import date

from nifty_research.core.config import ExecutionCostsConfig
from nifty_research.core.enums import OptionType, Side
from nifty_research.core.models import FillLeg, OptionContractKey
from nifty_research.execution.costs import TransactionCostModel
from nifty_research.execution.slippage import SlippageModel


class ExecutionSimulator:
    """Simulates multi-leg fills with adverse slippage and effective-dated NSE charges."""

    def __init__(self, costs_cfg: ExecutionCostsConfig) -> None:
        self.cost_model = TransactionCostModel(costs_cfg)
        self.slippage_model = SlippageModel(costs_cfg.slippage)

    def fill_leg(
        self,
        *,
        leg_name: str,
        contract: OptionContractKey,
        side: Side,
        lots: int,
        lot_size: int,
        reference_price: float,
        trade_date: date,
        is_stop_loss: bool = False,
        is_exercise_settlement: bool = False,
        spot_at_expiry: float | None = None,
    ) -> FillLeg:
        if is_exercise_settlement:
            if spot_at_expiry is None:
                raise ValueError("spot_at_expiry is required for exercise settlement")
            intrinsic = (
                max(0.0, spot_at_expiry - contract.strike)
                if contract.option_type == OptionType.CE
                else max(0.0, contract.strike - spot_at_expiry)
            )
            fill_price = intrinsic
            slip = 0.0
            costs = self.cost_model.compute_leg_cost(
                trade_date=trade_date,
                side=side,
                fill_price=fill_price,
                quantity=lots * lot_size,
                is_exercise_settlement=True,
                intrinsic_value_per_unit=intrinsic,
            )
        else:
            fill_price, slip = self.slippage_model.apply(
                reference_price=reference_price,
                side=side,
                is_stop_loss=is_stop_loss,
            )
            costs = self.cost_model.compute_leg_cost(
                trade_date=trade_date,
                side=side,
                fill_price=fill_price,
                quantity=lots * lot_size,
                is_exercise_settlement=False,
            )

        return FillLeg(
            leg_name=leg_name,
            contract=contract,
            side=side,
            lots=lots,
            lot_size=lot_size,
            reference_price=round(reference_price, 4),
            fill_price=round(fill_price, 4),
            slippage_points=round(slip, 4),
            costs=costs,
            is_exercise_settlement=is_exercise_settlement,
        )
