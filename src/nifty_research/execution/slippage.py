from __future__ import annotations

import math

from nifty_research.core.config import SlippageConfig
from nifty_research.core.enums import Side, SlippageMode


class SlippageModel:
    """Applies conservative adverse slippage to option leg reference prices."""

    def __init__(self, config: SlippageConfig) -> None:
        self.config = config

    def _round_tick(self, price: float, round_up: bool) -> float:
        tick = self.config.tick_size
        if tick <= 0:
            return max(0.0, price)
        scaled = price / tick
        rounded = math.ceil(scaled - 1e-9) if round_up else math.floor(scaled + 1e-9)
        return max(tick, round(rounded * tick, 4))

    def slippage_points(self, reference_price: float, is_stop_loss: bool = False) -> float:
        px = max(0.0, reference_price)
        mode = self.config.mode
        if mode == SlippageMode.ZERO:
            return 0.0
        if mode == SlippageMode.FIXED_BPS:
            base = px * (self.config.fixed_bps / 10_000.0)
        elif mode == SlippageMode.FIXED_POINTS:
            base = self.config.fixed_points_per_leg
        else:
            if px < self.config.low_premium_threshold:
                pct = self.config.low_premium_pct
            elif px < self.config.mid_premium_threshold:
                pct = self.config.mid_premium_pct
            else:
                pct = self.config.high_premium_pct
            base = max(self.config.min_slippage_points, px * pct)

        if is_stop_loss:
            base *= self.config.stop_loss_multiplier
        return round(base, 4)

    def apply(
        self,
        reference_price: float,
        side: Side,
        is_stop_loss: bool = False,
    ) -> tuple[float, float]:
        slip = self.slippage_points(reference_price, is_stop_loss=is_stop_loss)
        if slip == 0.0:
            return max(0.0, reference_price), 0.0
        if side == Side.BUY:
            fill = self._round_tick(reference_price + slip, round_up=True)
            actual_slip = max(0.0, fill - reference_price)
        else:
            raw_fill = max(self.config.tick_size, reference_price - slip)
            fill = self._round_tick(raw_fill, round_up=False)
            actual_slip = max(0.0, reference_price - fill)
        return fill, round(actual_slip, 4)
