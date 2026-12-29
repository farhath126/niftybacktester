from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime

from nifty_research.core.enums import ExitReason, SkipReason
from nifty_research.core.models import FixedContractBar, IronCondorPosition
from nifty_research.pricing.strike_selector import SelectedIronCondorLegs


class Strategy(ABC):
    """Base interface for option strategies (research & backtest only)."""

    @abstractmethod
    def is_entry_window(self, trade_date: date, expiry_date: date, timestamp: datetime) -> bool:
        ...

    @abstractmethod
    def select_entry_legs(
        self,
        chain: list[FixedContractBar],
        trade_date: date,
        expiry_date: date,
    ) -> tuple[SelectedIronCondorLegs | None, SkipReason | None, str]:
        ...

    @abstractmethod
    def evaluate_exit(
        self,
        position: IronCondorPosition,
        leg_bars: dict[str, FixedContractBar],
        trade_date: date,
        timestamp: datetime,
    ) -> ExitReason | None:
        ...
