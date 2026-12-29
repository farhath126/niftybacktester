from __future__ import annotations

from datetime import date, datetime

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import StrategyConfig
from nifty_research.core.enums import EvaluationMode, ExitReason, SkipReason
from nifty_research.core.models import FixedContractBar, IronCondorPosition
from nifty_research.pricing.strike_selector import SelectedIronCondorLegs, select_iron_condor_legs
from nifty_research.strategy.base import Strategy


class IronCondor45DTE(Strategy):
    """Monthly NIFTY 45-DTE defined-risk iron condor (version 1: no adjustments/rolling/re-entries)."""

    def __init__(self, config: StrategyConfig, calendar: MarketCalendar) -> None:
        self.config = config
        self.calendar = calendar
        self._entered_expiries: set[date] = set()

    def reset(self) -> None:
        self._entered_expiries.clear()

    def mark_expiry_processed(self, expiry_date: date) -> None:
        self._entered_expiries.add(expiry_date)

    def has_processed_expiry(self, expiry_date: date) -> bool:
        return expiry_date in self._entered_expiries

    def is_entry_window(self, trade_date: date, expiry_date: date, timestamp: datetime) -> bool:
        if expiry_date in self._entered_expiries:
            return False
        dte = self.calendar.calendar_dte(trade_date, expiry_date)
        if not (self.config.entry.min_calendar_dte <= dte <= self.config.entry.max_calendar_dte):
            return False
        target_date = self.calendar.select_entry_date(
            expiry=expiry_date,
            target_dte=self.config.entry.target_calendar_dte,
            fallback=self.config.entry.dte_fallback,
        )
        if trade_date != target_date:
            return False
        if self.config.entry.entry_time_ist:
            return timestamp.strftime("%H:%M") == self.config.entry.entry_time_ist
        return True

    def select_entry_legs(
        self,
        chain: list[FixedContractBar],
        trade_date: date,
        expiry_date: date,
    ) -> tuple[SelectedIronCondorLegs | None, SkipReason | None, str]:
        cal_dte = self.calendar.calendar_dte(trade_date, expiry_date)
        tte_years = max(cal_dte / self.config.pricing.calendar_days_per_year, 1.0 / 365.0)
        return select_iron_condor_legs(
            chain=chain,
            legs_cfg=self.config.legs,
            pricing_cfg=self.config.pricing,
            time_to_expiry_years=tte_years,
        )

    @staticmethod
    def _cost_to_close_points(leg_bars: dict[str, FixedContractBar], field: str = "close") -> float:
        sce = getattr(leg_bars["short_ce"], field)
        lce = getattr(leg_bars["long_ce"], field)
        spe = getattr(leg_bars["short_pe"], field)
        lpe = getattr(leg_bars["long_pe"], field)
        return (sce + spe) - (lce + lpe)

    def _worst_case_cost_to_close(self, leg_bars: dict[str, FixedContractBar]) -> float:
        # Conservative stress test: short legs buy back at high, long legs sell at low
        return (leg_bars["short_ce"].high + leg_bars["short_pe"].high) - (
            leg_bars["long_ce"].low + leg_bars["long_pe"].low
        )

    def evaluate_exit(
        self,
        position: IronCondorPosition,
        leg_bars: dict[str, FixedContractBar],
        trade_date: date,
        timestamp: datetime,
    ) -> ExitReason | None:
        if trade_date >= position.expiry_date:
            return ExitReason.EXPIRY_SETTLEMENT

        check_time = self.config.exits.exit_check_time_ist
        if check_time is not None and timestamp.strftime("%H:%M") != check_time:
            return None

        cal_dte = self.calendar.calendar_dte(trade_date, position.expiry_date)
        credit = position.initial_net_credit_points
        tp_threshold = credit * (1.0 - self.config.exits.profit_target_credit_pct)
        sl_threshold = credit * self.config.exits.stop_loss_credit_multiple

        close_cost = self._cost_to_close_points(leg_bars, field="close")
        if self.config.exits.evaluation_mode == EvaluationMode.WORST_CASE_OHLC:
            # Check SL first on worst-case intrabar prices
            stress_cost = self._worst_case_cost_to_close(leg_bars)
            if stress_cost >= sl_threshold:
                return ExitReason.STOP_LOSS
        else:
            if close_cost >= sl_threshold:
                return ExitReason.STOP_LOSS

        if close_cost <= tp_threshold:
            return ExitReason.PROFIT_TARGET

        if cal_dte <= self.config.exits.time_exit_calendar_dte:
            return ExitReason.TIME_EXIT

        return None
