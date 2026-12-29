import math
from datetime import date, datetime

import pytest

from nifty_research.core.config import LegsConfig, PricingConfig
from nifty_research.core.enums import OptionType, SkipReason
from nifty_research.core.models import FixedContractBar
from nifty_research.pricing.black76 import (
    black76_greeks,
    black76_price,
    estimate_forward_put_call_parity,
    implied_volatility_black76,
)
from nifty_research.pricing.strike_selector import select_iron_condor_legs


def test_black76_put_call_parity_and_iv_inversion() -> None:
    f, k, t, sigma, r = 24200.0, 24000.0, 45 / 365.0, 0.16, 0.068
    c = black76_price(f, k, t, sigma, r, OptionType.CE)
    p = black76_price(f, k, t, sigma, r, OptionType.PE)
    df = math.exp(-r * t)
    assert abs((c - p) - df * (f - k)) < 1e-6

    est_f = estimate_forward_put_call_parity([(k, c, p)], t, r)
    assert est_f is not None and abs(est_f - f) < 1e-4

    iv_c = implied_volatility_black76(c, f, k, t, r, OptionType.CE)
    iv_p = implied_volatility_black76(p, f, k, t, r, OptionType.PE)
    assert iv_c == pytest.approx(sigma, abs=1e-5)
    assert iv_p == pytest.approx(sigma, abs=1e-5)

    gc = black76_greeks(f, k, t, sigma, r, OptionType.CE)
    gp = black76_greeks(f, k, t, sigma, r, OptionType.PE)
    assert 0.0 < gc.delta < 1.0
    assert -1.0 < gp.delta < 0.0
    assert gc.gamma > 0 and gc.vega > 0


def _make_chain(spot: float = 24000.0, half_width: int = 1500) -> list[FixedContractBar]:
    ts = datetime(2025, 6, 10, 10, 0)
    td = date(2025, 6, 10)
    exp = date(2025, 7, 25)
    tte = 45 / 365.0
    r = 0.068
    f = spot * math.exp((r - 0.012) * tte)
    bars: list[FixedContractBar] = []
    for k in range(int(spot - half_width), int(spot + half_width) + 1, 50):
        for opt in (OptionType.CE, OptionType.PE):
            px = max(0.5, black76_price(f, float(k), tte, 0.14, r, opt))
            bars.append(
                FixedContractBar(
                    timestamp=ts,
                    trade_date=td,
                    expiry_date=exp,
                    strike=float(k),
                    option_type=opt,
                    open=px,
                    high=px,
                    low=px,
                    close=px,
                    volume=1000.0,
                    oi=10000.0,
                    spot=spot,
                    vendor_iv=0.14,
                    calendar_dte=45,
                )
            )
    return bars


def test_select_iron_condor_legs_20_delta_500_wings() -> None:
    chain = _make_chain(half_width=2200)
    selected, skip, detail = select_iron_condor_legs(
        chain, LegsConfig(), PricingConfig(), 45 / 365.0
    )
    assert skip is None, detail
    assert selected is not None
    assert selected.long_ce.strike - selected.short_ce.strike == 500.0
    assert selected.short_pe.strike - selected.long_pe.strike == 500.0
    assert selected.short_ce.delta == pytest.approx(0.20, abs=0.05)
    assert selected.short_pe.delta == pytest.approx(-0.20, abs=0.05)


def test_select_iron_condor_skips_when_long_wing_missing() -> None:
    # Wide enough for 20-delta short CE (~25200), too narrow for +500 wing (25700)
    chain = _make_chain(half_width=1400)
    selected, skip, _ = select_iron_condor_legs(
        chain, LegsConfig(), PricingConfig(), 45 / 365.0
    )
    assert selected is None
    assert skip == SkipReason.MISSING_LONG_WING


def test_select_iron_condor_skips_when_atm_plus_10_cannot_reach_20_delta() -> None:
    # Mimics DhanHQ ATM±10 (±500 pts) on NIFTY 50-pt grid
    chain = _make_chain(half_width=500)
    selected, skip, _ = select_iron_condor_legs(
        chain, LegsConfig(), PricingConfig(), 45 / 365.0
    )
    assert selected is None
    assert skip == SkipReason.DELTA_TOLERANCE_EXCEEDED
