from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm

from nifty_research.core.enums import OptionType
from nifty_research.core.models import Greeks


def spot_to_forward(
    spot: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> float:
    if time_to_expiry_years <= 0:
        return spot
    return spot * math.exp((risk_free_rate - dividend_yield) * time_to_expiry_years)


def estimate_forward_put_call_parity(
    strike_pairs: list[tuple[float, float, float]],
    time_to_expiry_years: float,
    risk_free_rate: float,
) -> float | None:
    """Estimate implied forward F = K + exp(rT) * (C - P) from matched (strike, call, put) pairs.

    Uses the median across near-ATM pairs (smallest |C - P|) for robustness against stale quotes.
    """
    if not strike_pairs or time_to_expiry_years <= 0:
        return None
    sorted_pairs = sorted(strike_pairs, key=lambda x: abs(x[1] - x[2]))
    top = sorted_pairs[: min(5, len(sorted_pairs))]
    df_inv = math.exp(risk_free_rate * time_to_expiry_years)
    forwards = sorted(k + df_inv * (c - p) for k, c, p in top if c > 0 and p > 0)
    if not forwards:
        return None
    mid = len(forwards) // 2
    if len(forwards) % 2 == 1:
        return forwards[mid]
    return 0.5 * (forwards[mid - 1] + forwards[mid])


def black76_price(
    forward: float,
    strike: float,
    time_to_expiry_years: float,
    sigma: float,
    risk_free_rate: float,
    option_type: OptionType,
) -> float:
    if time_to_expiry_years <= 0 or sigma <= 0:
        intrinsic = max(0.0, forward - strike) if option_type == OptionType.CE else max(0.0, strike - forward)
        df = math.exp(-risk_free_rate * max(time_to_expiry_years, 0.0))
        return df * intrinsic
    if forward <= 0 or strike <= 0:
        return 0.0
    sqrt_t = math.sqrt(time_to_expiry_years)
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * time_to_expiry_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df = math.exp(-risk_free_rate * time_to_expiry_years)
    if option_type == OptionType.CE:
        return df * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return df * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def black76_greeks(
    forward: float,
    strike: float,
    time_to_expiry_years: float,
    sigma: float,
    risk_free_rate: float,
    option_type: OptionType,
) -> Greeks:
    """Return Black-76 European option price and Greeks (forward delta, calendar-day theta)."""
    if time_to_expiry_years <= 1e-10 or sigma <= 1e-8:
        intrinsic = max(0.0, forward - strike) if option_type == OptionType.CE else max(0.0, strike - forward)
        if option_type == OptionType.CE:
            delta = 1.0 if forward > strike else (0.5 if forward == strike else 0.0)
        else:
            delta = -1.0 if forward < strike else (-0.5 if forward == strike else 0.0)
        return Greeks(price=intrinsic, iv=sigma, delta=delta, gamma=0.0, theta=0.0, vega=0.0)

    sqrt_t = math.sqrt(time_to_expiry_years)
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * time_to_expiry_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df = math.exp(-risk_free_rate * time_to_expiry_years)
    pdf_d1 = norm.pdf(d1)

    if option_type == OptionType.CE:
        price = df * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
        delta = df * norm.cdf(d1)
    else:
        price = df * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))
        delta = -df * norm.cdf(-d1)

    gamma = df * pdf_d1 / (forward * sigma * sqrt_t)
    vega = df * forward * pdf_d1 * sqrt_t
    theta_annual = (
        -df * forward * pdf_d1 * sigma / (2.0 * sqrt_t)
        + risk_free_rate * price
    )
    return Greeks(
        price=float(price),
        iv=float(sigma),
        delta=float(delta),
        gamma=float(gamma),
        theta=float(theta_annual / 365.0),
        vega=float(vega),
    )


def implied_volatility_black76(
    market_price: float,
    forward: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    option_type: OptionType,
    min_iv: float = 0.01,
    max_iv: float = 3.00,
) -> float | None:
    """Invert Black-76 via Brent's method. Returns None if price violates arbitrage bounds."""
    if market_price <= 0 or forward <= 0 or strike <= 0 or time_to_expiry_years <= 1e-8:
        return None
    df = math.exp(-risk_free_rate * time_to_expiry_years)
    lower_bound = df * (
        max(0.0, forward - strike) if option_type == OptionType.CE else max(0.0, strike - forward)
    )
    upper_bound = df * forward if option_type == OptionType.CE else df * strike
    if market_price < lower_bound - 1e-6 or market_price > upper_bound + 1e-6:
        return None
    if market_price <= lower_bound + 1e-8:
        return min_iv

    def obj(sigma: float) -> float:
        return (
            black76_price(forward, strike, time_to_expiry_years, sigma, risk_free_rate, option_type)
            - market_price
        )

    f_low = obj(min_iv)
    f_high = obj(max_iv)
    if f_low > 0:
        return min_iv
    if f_high < 0:
        return None
    try:
        return float(brentq(obj, min_iv, max_iv, xtol=1e-6, maxiter=100))
    except ValueError:
        return None
