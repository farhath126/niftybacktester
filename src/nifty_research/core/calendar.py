from __future__ import annotations

import calendar
from datetime import date, timedelta

from nifty_research.core.config import MarketSpecsConfig


class MarketCalendar:
    """Effective-dated NSE NIFTY market calendar, lot sizes, and monthly expiry rules."""

    def __init__(self, specs: MarketSpecsConfig) -> None:
        self.specs = specs
        self._holidays: set[date] = set(specs.holidays)
        self._lot_schedules = sorted(specs.lot_size_schedules, key=lambda s: s.effective_from)
        self._expiry_schedules = sorted(specs.expiry_weekday_schedules, key=lambda s: s.effective_from)

    def is_trading_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self._holidays

    def prev_trading_day(self, d: date, inclusive: bool = False) -> date:
        cur = d if inclusive else d - timedelta(days=1)
        while not self.is_trading_day(cur):
            cur -= timedelta(days=1)
        return cur

    def next_trading_day(self, d: date, inclusive: bool = False) -> date:
        cur = d if inclusive else d + timedelta(days=1)
        while not self.is_trading_day(cur):
            cur += timedelta(days=1)
        return cur

    def trading_days_between(self, start: date, end: date) -> list[date]:
        days: list[date] = []
        cur = start
        while cur <= end:
            if self.is_trading_day(cur):
                days.append(cur)
            cur += timedelta(days=1)
        return days

    def get_lot_size(self, as_of: date) -> int:
        chosen = None
        for sched in self._lot_schedules:
            if sched.effective_from <= as_of:
                chosen = sched.lot_size
        if chosen is None:
            raise ValueError(f"No lot size schedule defined on or before {as_of}")
        return chosen

    def get_expiry_weekday(self, as_of: date) -> int:
        chosen = None
        for sched in self._expiry_schedules:
            if sched.effective_from <= as_of:
                chosen = sched.weekday
        if chosen is None:
            raise ValueError(f"No expiry weekday schedule defined on or before {as_of}")
        return chosen

    def monthly_expiry_for(self, year: int, month: int) -> date:
        """Compute the NSE monthly expiry date for (year, month), rolling back for holidays."""
        last_dom = calendar.monthrange(year, month)[1]
        ref_date = date(year, month, 1)
        target_weekday = self.get_expiry_weekday(ref_date)
        cur = date(year, month, last_dom)
        while cur.weekday() != target_weekday:
            cur -= timedelta(days=1)
        return self.prev_trading_day(cur, inclusive=True)

    def monthly_expiries_between(self, start: date, end: date) -> list[date]:
        expiries: list[date] = []
        y, m = start.year, start.month
        while (y, m) <= (end.year, end.month):
            exp = self.monthly_expiry_for(y, m)
            if start <= exp <= end:
                expiries.append(exp)
            if m == 12:
                y, m = y + 1, 1
            else:
                m += 1
        return expiries

    def resolve_expiry_for_code(self, as_of: date, expiry_code: int) -> date:
        """Resolve monthly expiry corresponding to Dhan's expiryCode (1=near, 2=next, 3=far)."""
        if expiry_code < 1:
            raise ValueError(f"expiry_code must be >= 1, got {expiry_code}")
        y, m = as_of.year, as_of.month
        cur_month_exp = self.monthly_expiry_for(y, m)
        if as_of > cur_month_exp:
            # Already past current month's expiry; near expiry is next month
            if m == 12:
                y, m = y + 1, 1
            else:
                m += 1
        offset = expiry_code - 1
        total_months = (y * 12 + (m - 1)) + offset
        ty, tm = divmod(total_months, 12)
        return self.monthly_expiry_for(ty, tm + 1)

    @staticmethod
    def calendar_dte(as_of: date, expiry: date) -> int:
        return (expiry - as_of).days

    def select_entry_date(
        self,
        expiry: date,
        target_dte: int,
        fallback: str = "nearest_trading_day",
    ) -> date:
        raw = expiry - timedelta(days=target_dte)
        if self.is_trading_day(raw):
            return raw
        prev_td = self.prev_trading_day(raw, inclusive=False)
        next_td = self.next_trading_day(raw, inclusive=False)
        if fallback == "nearest_prior":
            return prev_td
        if fallback == "nearest_next":
            return next_td
        # nearest_trading_day (tie -> earlier day for conservative earlier DTE)
        if (raw - prev_td) <= (next_td - raw):
            return prev_td
        return next_td

    def round_to_strike(self, price: float, step: int | None = None) -> float:
        s = step if step is not None else self.specs.strike_step
        return float(round(price / s) * s)
