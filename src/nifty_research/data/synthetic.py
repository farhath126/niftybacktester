from __future__ import annotations

import math
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.enums import OptionType
from nifty_research.pricing.black76 import black76_price, spot_to_forward


def generate_synthetic_monthly_dataset(
    calendar: MarketCalendar,
    *,
    start_date: date = date(2024, 1, 1),
    end_date: date = date(2025, 12, 31),
    initial_spot: float = 22000.0,
    annual_drift: float = 0.08,
    annual_vol: float = 0.14,
    risk_free_rate: float = 0.068,
    dividend_yield: float = 0.012,
    entry_time: time = time(10, 0),
    exit_check_time: time = time(15, 15),
    strike_half_width_points: int = 2600,
    strike_step: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, arbitrage-consistent synthetic fixed-contract NIFTY dataset.

    Used strictly for automated testing, pipeline verification, and dashboard demos —
    NOT a substitute for real historical market data and NOT evidence of strategy profitability.
    """
    rng = np.random.default_rng(seed)
    trading_days = calendar.trading_days_between(start_date, end_date)
    if not trading_days:
        return pd.DataFrame()

    # Build a daily spot path with intraday open/close steps (2 bars per day: 10:00 & 15:15 IST)
    dt_half = 1.0 / (252.0 * 2.0)
    spots: dict[datetime, float] = {}
    s = initial_spot
    for td in trading_days:
        for bar_t in (entry_time, exit_check_time):
            z = float(rng.standard_normal())
            s = s * math.exp((annual_drift - 0.5 * annual_vol * annual_vol) * dt_half + annual_vol * math.sqrt(dt_half) * z)
            spots[datetime.combine(td, bar_t)] = round(s, 2)

    # Monthly expiries covering the date window (including one extra month ahead for 45 DTE)
    exp_end = date(end_date.year + (1 if end_date.month >= 11 else 0), ((end_date.month + 1) % 12) + 1, 28)
    expiries = calendar.monthly_expiries_between(start_date, exp_end)

    # Pre-assign a mild volatility smile + slowly varying IV regime per expiry
    rows: list[dict] = []
    timestamps = sorted(spots.keys())
    base_iv_series = np.clip(0.135 + 0.03 * np.sin(np.linspace(0, 6.0, len(timestamps))) + rng.normal(0, 0.008, len(timestamps)), 0.09, 0.30)

    for exp in expiries:
        # Pick strikes centered around the spot when DTE is ~45 (or nearest available day)
        exp_ts_list = [ts for ts in timestamps if 0 <= (exp - ts.date()).days <= 55]
        if not exp_ts_list:
            continue
        mid_spot = spots[exp_ts_list[0]]
        center_strike = round(mid_spot / strike_step) * strike_step
        strikes = list(
            range(
                int(center_strike - strike_half_width_points),
                int(center_strike + strike_half_width_points) + 1,
                strike_step,
            )
        )

        for ts in exp_ts_list:
            idx = timestamps.index(ts)
            spot = spots[ts]
            td = ts.date()
            cal_dte = calendar.calendar_dte(td, exp)
            tte = max(cal_dte / 365.0, 0.0)
            if cal_dte == 0 and ts.time() == exit_check_time:
                tte = 0.0
            fwd = spot_to_forward(spot, tte, risk_free_rate, dividend_yield)
            atm_iv = float(base_iv_series[idx])

            for k in strikes:
                moneyness = math.log(k / max(fwd, 1.0))
                # Gentle put skew (realistic index smile)
                iv = float(np.clip(atm_iv - 0.18 * moneyness + 0.55 * moneyness * moneyness, 0.08, 0.45))
                for opt_type in (OptionType.CE, OptionType.PE):
                    px = black76_price(fwd, float(k), tte, iv, risk_free_rate, opt_type)
                    px = round(max(0.05, px), 2)
                    vol_sim = int(max(50, 5000 * math.exp(-abs(moneyness) * 18)))
                    oi_sim = int(vol_sim * 12)
                    rows.append(
                        {
                            "timestamp": ts,
                            "trade_date": td,
                            "expiry_date": exp,
                            "strike": float(k),
                            "option_type": opt_type.value,
                            "open": px,
                            "high": round(px * 1.02, 2),
                            "low": round(max(0.05, px * 0.98), 2),
                            "close": px,
                            "volume": float(vol_sim),
                            "oi": float(oi_sim),
                            "spot": spot,
                            "vendor_iv": round(iv, 4),
                            "source_relative_strike": "SYNTHETIC",
                            "calendar_dte": cal_dte,
                            "quality_flags": "SYNTHETIC",
                        }
                    )

    return pd.DataFrame(rows)
