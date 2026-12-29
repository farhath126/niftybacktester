from datetime import date

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config


def test_lot_size_effective_dates() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    assert cal.get_lot_size(date(2023, 6, 15)) == 50
    assert cal.get_lot_size(date(2024, 6, 15)) == 25
    assert cal.get_lot_size(date(2024, 12, 10)) == 75
    assert cal.get_lot_size(date(2025, 11, 10)) == 65
    assert cal.get_lot_size(date(2026, 12, 24)) == 65


def test_expiry_weekday_transition_thursday_to_tuesday() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    # Aug 2025: last Thursday -> Aug 28, 2025
    aug_2025 = cal.monthly_expiry_for(2025, 8)
    assert aug_2025 == date(2025, 8, 28)
    assert aug_2025.weekday() == 3

    # Sep 2025: shifted to last Tuesday -> Sep 30, 2025
    sep_2025 = cal.monthly_expiry_for(2025, 9)
    assert sep_2025 == date(2025, 9, 30)
    assert sep_2025.weekday() == 1


def test_resolve_expiry_for_code() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    assert cal.resolve_expiry_for_code(date(2025, 6, 10), 1) == date(2025, 6, 26)
    assert cal.resolve_expiry_for_code(date(2025, 6, 10), 2) == date(2025, 7, 31)
    assert cal.resolve_expiry_for_code(date(2025, 6, 10), 3) == date(2025, 8, 28)
    # After June expiry, expiryCode=1 rolls to July
    assert cal.resolve_expiry_for_code(date(2025, 6, 27), 1) == date(2025, 7, 31)


def test_select_entry_date_skips_weekend() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    exp = date(2025, 6, 26)
    entry = cal.select_entry_date(exp, target_dte=45, fallback="nearest_trading_day")
    assert cal.is_trading_day(entry)
    assert abs(cal.calendar_dte(entry, exp) - 45) <= 2
