"""European-style NIFTY index option pricing, IV inversion, and analytical Greeks.

Model assumptions (explicitly documented and exported into audit records):
1. Exercise style: European (NIFTY 50 index options are European cash-settled).
2. Models supported:
   - `black76` (default): Uses implied forward F (put-call parity median from near-ATM
     paired quotes when available, else F = S * exp((r - q) * T)). Preferred for index
     options because dividend timing / borrow / futures basis is embedded directly in F.
     Note: Black-76 delta is discounted forward delta:
       Call: exp(-rT) * N(d1)
       Put:  -exp(-rT) * N(-d1)
     Parity: Δ_C - Δ_P = exp(-rT).
   - `bsm` (Black-Scholes-Merton spot model): Uses underlying spot S, constant continuously
     compounded risk-free rate r, and constant continuous dividend yield q.
     Delta is spot delta:
       Call: exp(-qT) * N(d1)
       Put:  -exp(-qT) * N(-d1)
     Parity: Δ_C - Δ_P = exp(-qT).
3. Volatility: Constant lognormal sigma per contract (smile captured via per-strike IV).
4. Time to expiry: Exact timestamp difference between valuation timestamp and expiry close
   (default 15:30:00 Asia/Kolkata) divided by `365.25 * 86400` seconds.
   On expiry day before 15:30 IST, remaining intraday fraction is preserved.
   At/after expiry close, T = 0 and intrinsic payoff / step delta are returned.
5. Theta unit: INR points per calendar day (annual theta / 365.25).
6. Vega unit: INR points per 1.00 vol unit (divide by 100 for a 1 percentage-point IV move).
7. Provenance: All returned Greeks are *model-calculated* (`calculated_*`) and are
   NEVER represented as exchange-provided Greeks.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel, ConfigDict
from scipy.optimize import brentq
from scipy.stats import norm

from nifty_research.core.enums import OptionType
from nifty_research.core.models import Greeks

SECONDS_PER_JULIAN_YEAR = 365.25 * 86400.0


class PricingAssumptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["black76", "bsm"] = "black76"
    exercise_style: str = "European"
    risk_free_rate: float = 0.068
    dividend_yield: float = 0.012
    use_put_call_parity_forward: bool = True
    expiry_close_time_ist: str = "15:30"
    day_count_basis: str = "ACT/365.25_EXACT_SECONDS"
    theta_unit: str = "points_per_calendar_day"
    vega_unit: str = "points_per_100pct_vol"
    min_iv: float = 0.01
    max_iv: float = 3.00


def compute_time_to_expiry_years(
    valuation_ts: datetime,
    expiry_date: date,
    *,
    expiry_close_time: time = time(15, 30),
) -> float:
    """Compute exact remaining time to expiry in years using actual timestamps.

    - Before expiry day close: positive fraction of Julian year (365.25 * 86400 s).
    - On expiry day at 10:00 IST (vs 15:30 close): 5.5 / (365.25 * 24) years.
    - At or after expiry close: 0.0.
    """
    expiry_dt = datetime.combine(expiry_date, expiry_close_time)
    val_naive = valuation_ts.replace(tzinfo=None) if valuation_ts.tzinfo is not None else valuation_ts
    remaining_seconds = (expiry_dt - val_naive).total_seconds()
    if remaining_seconds <= 0.0:
        return 0.0
    return remaining_seconds / SECONDS_PER_JULIAN_YEAR


def _expiry_greeks(underlying_px: float, strike: float, option_type: OptionType) -> Greeks:
    if option_type == OptionType.CE:
        intrinsic = max(0.0, underlying_px - strike)
        delta = 1.0 if underlying_px > strike else (0.5 if underlying_px == strike else 0.0)
    else:
        intrinsic = max(0.0, strike - underlying_px)
        delta = -1.0 if underlying_px < strike else (-0.5 if underlying_px == strike else 0.0)
    return Greeks(price=intrinsic, iv=None, delta=delta, gamma=0.0, theta=0.0, vega=0.0)


def bsm_price(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    sigma: float,
    risk_free_rate: float,
    dividend_yield: float,
    option_type: OptionType,
) -> float:
    """European Black-Scholes-Merton option price on spot underlying."""
    if time_to_expiry_years <= 1e-10 or sigma <= 1e-8:
        intrinsic = max(0.0, spot - strike) if option_type == OptionType.CE else max(0.0, strike - spot)
        return math.exp(-risk_free_rate * max(time_to_expiry_years, 0.0)) * intrinsic
    if spot <= 0 or strike <= 0:
        return 0.0
    sqrt_t = math.sqrt(time_to_expiry_years)
    d1 = (
        math.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * sigma * sigma) * time_to_expiry_years
    ) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df_q = math.exp(-dividend_yield * time_to_expiry_years)
    df_r = math.exp(-risk_free_rate * time_to_expiry_years)
    if option_type == OptionType.CE:
        return df_q * spot * norm.cdf(d1) - df_r * strike * norm.cdf(d2)
    return df_r * strike * norm.cdf(-d2) - df_q * spot * norm.cdf(-d1)


def bsm_greeks(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    sigma: float,
    risk_free_rate: float,
    dividend_yield: float,
    option_type: OptionType,
) -> Greeks:
    """European Black-Scholes-Merton analytical price and Greeks."""
    if time_to_expiry_years <= 1e-10 or sigma <= 1e-8:
        return _expiry_greeks(spot, strike, option_type)

    sqrt_t = math.sqrt(time_to_expiry_years)
    d1 = (
        math.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * sigma * sigma) * time_to_expiry_years
    ) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df_q = math.exp(-dividend_yield * time_to_expiry_years)
    df_r = math.exp(-risk_free_rate * time_to_expiry_years)
    pdf_d1 = norm.pdf(d1)

    if option_type == OptionType.CE:
        price = df_q * spot * norm.cdf(d1) - df_r * strike * norm.cdf(d2)
        delta = df_q * norm.cdf(d1)
        theta_annual = (
            -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - risk_free_rate * strike * df_r * norm.cdf(d2)
            + dividend_yield * spot * df_q * norm.cdf(d1)
        )
    else:
        price = df_r * strike * norm.cdf(-d2) - df_q * spot * norm.cdf(-d1)
        delta = -df_q * norm.cdf(-d1)
        theta_annual = (
            -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + risk_free_rate * strike * df_r * norm.cdf(-d2)
            - dividend_yield * spot * df_q * norm.cdf(-d1)
        )

    gamma = (df_q * pdf_d1) / (spot * sigma * sqrt_t)
    vega = spot * df_q * pdf_d1 * sqrt_t
    return Greeks(
        price=float(price),
        iv=float(sigma),
        delta=float(delta),
        gamma=float(gamma),
        theta=float(theta_annual / 365.25),
        vega=float(vega),
    )


def implied_volatility_bsm(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    option_type: OptionType,
    min_iv: float = 0.01,
    max_iv: float = 3.00,
) -> float | None:
    """Invert European BSM implied volatility via Brent's method."""
    if market_price <= 0 or spot <= 0 or strike <= 0 or time_to_expiry_years <= 1e-10:
        return None
    df_q = math.exp(-dividend_yield * time_to_expiry_years)
    df_r = math.exp(-risk_free_rate * time_to_expiry_years)
    if option_type == OptionType.CE:
        lower = max(0.0, spot * df_q - strike * df_r)
        upper = spot * df_q
    else:
        lower = max(0.0, strike * df_r - spot * df_q)
        upper = strike * df_r

    if market_price < lower - 1e-6 or market_price > upper + 1e-6:
        return None
    if market_price <= lower + 1e-8:
        return min_iv

    def obj(sigma: float) -> float:
        return (
            bsm_price(spot, strike, time_to_expiry_years, sigma, risk_free_rate, dividend_yield, option_type)
            - market_price
        )

    if obj(min_iv) > 0:
        return min_iv
    if obj(max_iv) < 0:
        return None
    try:
        return float(brentq(obj, min_iv, max_iv, xtol=1e-6, maxiter=100))
    except ValueError:
        return None
