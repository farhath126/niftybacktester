from __future__ import annotations

import math
from datetime import date, datetime, time

import pandas as pd
import pytest

from nifty_research.core.enums import OptionType
from nifty_research.pricing.black76 import black76_greeks, black76_price, spot_to_forward
from nifty_research.pricing.european_greeks import (
    bsm_greeks,
    bsm_price,
    compute_time_to_expiry_years,
    implied_volatility_bsm,
)
from nifty_research.pricing.ic_constructor import ICConstructionConfig, IronCondorConstructor


def test_call_and_put_delta_properties_and_bsm_black76_equivalence() -> None:
    s, k, t, sigma, r, q = 24600.0, 24600.0, 45 / 365.25, 0.14, 0.068, 0.012
    f = spot_to_forward(s, t, r, q)

    # Exact price equivalence between BSM(S, r, q) and Black-76(F, r)
    c_bsm = bsm_price(s, k, t, sigma, r, q, OptionType.CE)
    c_b76 = black76_price(f, k, t, sigma, r, OptionType.CE)
    p_bsm = bsm_price(s, k, t, sigma, r, q, OptionType.PE)
    p_b76 = black76_price(f, k, t, sigma, r, OptionType.PE)
    assert c_bsm == pytest.approx(c_b76, abs=1e-6)
    assert p_bsm == pytest.approx(p_b76, abs=1e-6)

    gc = bsm_greeks(s, k, t, sigma, r, q, OptionType.CE)
    gp = bsm_greeks(s, k, t, sigma, r, q, OptionType.PE)
    assert 0.0 < gc.delta < 1.0
    assert -1.0 < gp.delta < 0.0
    # Spot delta parity: Δ_C - Δ_P = exp(-qT)
    assert (gc.delta - gp.delta) == pytest.approx(math.exp(-q * t), abs=1e-6)

    # Forward delta parity: Δ_C - Δ_P = exp(-rT)
    gc76 = black76_greeks(f, k, t, sigma, r, OptionType.CE)
    gp76 = black76_greeks(f, k, t, sigma, r, OptionType.PE)
    assert (gc76.delta - gp76.delta) == pytest.approx(math.exp(-r * t), abs=1e-6)

    # BSM IV inversion
    iv_c = implied_volatility_bsm(c_bsm, s, k, t, r, q, OptionType.CE)
    assert iv_c == pytest.approx(sigma, abs=1e-5)

    # Monotonicity in strike
    gc_otm = bsm_greeks(s, k + 500, t, sigma, r, q, OptionType.CE)
    gp_otm = bsm_greeks(s, k - 500, t, sigma, r, q, OptionType.PE)
    assert gc_otm.delta < gc.delta
    assert gp_otm.delta > gp.delta  # closer to 0


def test_expiry_time_calculations_including_expiry_day() -> None:
    exp = date(2025, 6, 26)
    # 1) Exact expiry close (15:30 IST) -> 0.0
    assert compute_time_to_expiry_years(datetime(2025, 6, 26, 15, 30), exp) == 0.0
    # 2) Post-expiry -> 0.0
    assert compute_time_to_expiry_years(datetime(2025, 6, 27, 10, 0), exp) == 0.0
    # 3) Expiry-day morning (10:00 IST -> 5.5 hours remaining)
    tte_exp_am = compute_time_to_expiry_years(datetime(2025, 6, 26, 10, 0), exp)
    expected_am = (5.5 * 3600.0) / (365.25 * 86400.0)
    assert tte_exp_am == pytest.approx(expected_am, abs=1e-9)
    # 4) Step delta at expiry
    g_itm = bsm_greeks(24700.0, 24600.0, 0.0, 0.14, 0.068, 0.012, OptionType.CE)
    g_otm = bsm_greeks(24500.0, 24600.0, 0.0, 0.14, 0.068, 0.012, OptionType.CE)
    assert g_itm.delta == 1.0 and g_itm.price == 100.0
    assert g_otm.delta == 0.0 and g_otm.price == 0.0


def _make_snapshot(
    *,
    spot: float = 24000.0,
    exp: date = date(2025, 7, 31),
    entry_ts: datetime = datetime(2025, 6, 16, 15, 30),
    half_width: int = 2200,
    drop_strike: float | None = None,
    include_quotes: bool = False,
    spread_pct: float = 2.0,
    volume: float = 500.0,
    oi: float = 10000.0,
) -> pd.DataFrame:
    tte = compute_time_to_expiry_years(entry_ts, exp)
    fwd = spot_to_forward(spot, tte, 0.068, 0.012)
    rows = []
    for k in range(int(spot - half_width), int(spot + half_width) + 1, 50):
        if drop_strike is not None and float(k) == drop_strike:
            continue
        for opt in (OptionType.CE, OptionType.PE):
            px = max(1.0, black76_price(fwd, float(k), tte, 0.14, 0.068, opt))
            rec = {
                "timestamp": entry_ts,
                "trade_date": entry_ts.date(),
                "expiry_date": exp,
                "strike": float(k),
                "option_type": opt.value,
                "close": px,
                "volume": volume,
                "oi": oi,
                "spot": spot,
                "vendor_iv": 14.0,
            }
            if include_quotes:
                half_sp = px * (spread_pct / 200.0)
                rec["bid"] = px - half_sp
                rec["ask"] = px + half_sp
            rows.append(rec)
    return pd.DataFrame(rows)


def test_ic_constructor_selects_and_audits_all_four_legs() -> None:
    snap = _make_snapshot(include_quotes=True, spread_pct=1.0)
    c = IronCondorConstructor(
        ICConstructionConfig(
            short_delta=0.20,
            delta_tolerance=0.05,
            wing_width_points=500.0,
            min_credit_points=20.0,
            min_liquidity_volume=100.0,
            max_bid_ask_spread_pct=5.0,
        )
    )
    rec = c.construct(snap, entry_timestamp=datetime(2025, 6, 16, 15, 30), expiry_date=date(2025, 7, 31))
    assert rec.eligible, rec.rejection_detail
    assert rec.greek_source == "calculated_black76_parity"  # Never claims exchange Greeks
    assert rec.long_ce_strike - rec.short_ce_strike == 500.0
    assert rec.short_pe_strike - rec.long_pe_strike == 500.0
    assert rec.bid_ask_check_status == "checked"
    assert len(rec.legs) == 4
    assert rec.net_credit_points is not None and rec.net_credit_points > 20.0


def test_ic_constructor_rejects_missing_greeks_missing_wing_liquidity_and_spread() -> None:
    ts = datetime(2025, 6, 16, 15, 30)
    exp = date(2025, 7, 31)
    base_cfg = ICConstructionConfig(short_delta=0.20, delta_tolerance=0.05, wing_width_points=500.0)

    # 1) Missing Greeks (negative / impossible arbitrage prices)
    bad_snap = pd.DataFrame(
        [
            {"option_type": "CE", "strike": 25000.0, "close": 0.0, "spot": 24000.0, "volume": 100.0, "oi": 1000.0},
            {"option_type": "PE", "strike": 23000.0, "close": -5.0, "spot": 24000.0, "volume": 100.0, "oi": 1000.0},
        ]
    )
    r_bad = IronCondorConstructor(base_cfg).construct(bad_snap, entry_timestamp=ts, expiry_date=exp)
    assert not r_bad.eligible and r_bad.rejection_reason == "INVALID_GREEKS"

    # 2) Missing protective wing (never substitutes nearby strike)
    ok_rec = IronCondorConstructor(base_cfg).construct(_make_snapshot(), entry_timestamp=ts, expiry_date=exp)
    assert ok_rec.eligible and ok_rec.long_ce_strike is not None
    r_miss = IronCondorConstructor(base_cfg).construct(
        _make_snapshot(drop_strike=ok_rec.long_ce_strike), entry_timestamp=ts, expiry_date=exp
    )
    assert not r_miss.eligible and r_miss.rejection_reason == "MISSING_LONG_WING"

    # 3) Liquidity filter
    r_liq = IronCondorConstructor(
        ICConstructionConfig(min_liquidity_volume=5000.0)
    ).construct(_make_snapshot(volume=100.0), entry_timestamp=ts, expiry_date=exp)
    assert not r_liq.eligible and r_liq.rejection_reason == "MIN_VOLUME_NOT_MET"

    # 4) Bid-ask spread filter
    r_sp = IronCondorConstructor(
        ICConstructionConfig(max_bid_ask_spread_pct=2.0)
    ).construct(_make_snapshot(include_quotes=True, spread_pct=10.0), entry_timestamp=ts, expiry_date=exp)
    assert not r_sp.eligible and r_sp.rejection_reason == "BID_ASK_SPREAD_EXCEEDED"


def test_delta_tie_breaks_deterministically_further_otm() -> None:
    """Two CE strikes with exact symmetric delta distance from 0.20 -> higher strike (further OTM) wins."""
    ts = datetime(2025, 6, 16, 15, 30)
    exp = date(2025, 7, 31)
    tte = compute_time_to_expiry_years(ts, exp)
    spot = 24000.0
    fwd = spot_to_forward(spot, tte, 0.068, 0.012)
    # Build two CE strikes whose deltas straddle 0.20 identically (using exact inverse)
    from scipy.optimize import brentq
    k_high_d = brentq(lambda k: black76_greeks(fwd, k, tte, 0.14, 0.068, OptionType.CE).delta - 0.21, 24000, 27000)
    k_low_d = brentq(lambda k: black76_greeks(fwd, k, tte, 0.14, 0.068, OptionType.CE).delta - 0.19, 24000, 27000)
    pe_k = brentq(lambda k: black76_greeks(fwd, k, tte, 0.14, 0.068, OptionType.PE).delta + 0.20, 21000, 24000)

    def _row(opt: OptionType, k: float) -> dict:
        px = black76_price(fwd, k, tte, 0.14, 0.068, opt)
        return {"option_type": opt.value, "strike": round(k, 2), "close": px, "spot": spot, "volume": 100.0, "oi": 1000.0}

    snap = pd.DataFrame([
        _row(OptionType.CE, k_high_d),
        _row(OptionType.CE, k_low_d),
        _row(OptionType.CE, round(k_low_d, 2) + 500.0),
        _row(OptionType.PE, pe_k),
        _row(OptionType.PE, round(pe_k, 2) - 500.0),
    ])
    rec = IronCondorConstructor(ICConstructionConfig(short_delta=0.20, delta_tolerance=0.05)).construct(
        snap, entry_timestamp=ts, expiry_date=exp
    )
    assert rec.eligible, rec.rejection_detail
    assert rec.short_ce_strike == round(k_low_d, 2)  # Higher strike (further OTM) wins tie!
