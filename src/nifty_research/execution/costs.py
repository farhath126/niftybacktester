from __future__ import annotations

from datetime import date

from nifty_research.core.config import ExecutionCostsConfig
from nifty_research.core.enums import Side
from nifty_research.core.models import CostBreakdown


class TransactionCostModel:
    """Effective-dated NSE index options statutory & brokerage cost engine."""

    def __init__(self, config: ExecutionCostsConfig) -> None:
        self.config = config
        self._stt = sorted(config.stt_schedules, key=lambda s: s.effective_from)
        self._exch = sorted(config.exchange_charge_schedules, key=lambda s: s.effective_from)

    def _stt_rates(self, trade_date: date) -> tuple[float, float]:
        chosen = None
        for s in self._stt:
            if s.effective_from <= trade_date:
                chosen = (s.sell_premium_rate, s.exercise_intrinsic_rate)
        if chosen is None:
            raise ValueError(f"No STT schedule effective on or before {trade_date}")
        return chosen

    def _exchange_rate(self, trade_date: date) -> float:
        chosen = None
        for s in self._exch:
            if s.effective_from <= trade_date:
                chosen = s.rate
        if chosen is None:
            raise ValueError(f"No exchange charge schedule effective on or before {trade_date}")
        return chosen

    def compute_leg_cost(
        self,
        *,
        trade_date: date,
        side: Side,
        fill_price: float,
        quantity: int,
        is_exercise_settlement: bool = False,
        intrinsic_value_per_unit: float = 0.0,
    ) -> CostBreakdown:
        """Compute itemized INR charges for one executed option leg order."""
        if quantity <= 0:
            return CostBreakdown()

        turnover = max(0.0, fill_price) * quantity
        sell_stt_rate, exercise_stt_rate = self._stt_rates(trade_date)
        exch_rate = self._exchange_rate(trade_date)

        if is_exercise_settlement:
            # Exchange exercise settlement has no brokerage order placement; ITM buyer pays exercise STT.
            stt = 0.0
            if side == Side.SELL and intrinsic_value_per_unit > 0:
                # Closing a long option via ITM exercise
                stt = intrinsic_value_per_unit * quantity * exercise_stt_rate
            return CostBreakdown(stt=stt)

        brokerage = self.config.brokerage.flat_per_order_inr
        stt = turnover * sell_stt_rate if side == Side.SELL else 0.0
        exchange_txn = turnover * exch_rate
        stamp_duty = turnover * self.config.stamp_duty.buy_rate if side == Side.BUY else 0.0
        sebi = turnover * self.config.sebi_turnover.rate
        ipft = turnover * self.config.ipft.rate
        gst = (brokerage + exchange_txn + sebi + ipft) * self.config.gst.rate

        return CostBreakdown(
            brokerage=round(brokerage, 4),
            stt=round(stt, 4),
            exchange_txn=round(exchange_txn, 4),
            stamp_duty=round(stamp_duty, 4),
            sebi_turnover=round(sebi, 4),
            ipft=round(ipft, 4),
            gst=round(gst, 4),
        )
