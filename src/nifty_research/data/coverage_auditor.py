from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import brentq

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import StrategyConfig
from nifty_research.core.enums import OptionType
from nifty_research.pricing.black76 import black76_greeks, implied_volatility_black76, spot_to_forward


class DataCoverageGateError(RuntimeError):
    """Raised by BacktestEngine when historical data fails the required coverage threshold."""


class LegAuditDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    leg_name: str  # short_ce, long_ce, short_pe, long_pe
    option_type: str
    required_strike: float
    entry_offset_from_atm_steps: int
    entry_distance_points: float
    outside_atm_plus_minus_10_at_entry: bool
    available_at_entry: bool
    missing_at_entry: bool
    missing_during_trade: bool
    max_distance_from_atm_steps: int | None = None
    max_distance_points: float | None = None
    outside_atm_plus_minus_10_during_trade: bool = False
    expected_bars: int = 0
    observed_bars: int = 0
    missing_bars: int = 0
    missing_open_prices: int = 0
    missing_close_prices: int = 0
    zero_volume_bars: int = 0
    sample_missing_timestamps: list[str] = Field(default_factory=list)


class CycleAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expiry_date: date
    intended_entry_date: date
    entry_timestamp: datetime | None = None
    entry_calendar_dte: int
    time_exit_date: date
    year: int
    entry_data_present: bool
    entry_spot: float | None = None
    entry_atm_strike: float | None = None
    entry_atm_iv: float | None = None
    iv_source: str = "unavailable"
    short_ce_strike: float | None = None
    long_ce_strike: float | None = None
    short_pe_strike: float | None = None
    long_pe_strike: float | None = None
    max_entry_distance_points: float | None = None
    max_entry_distance_steps: int | None = None
    max_lifecycle_distance_points: float | None = None
    max_lifecycle_distance_steps: int | None = None
    all_four_legs_at_entry: bool = False
    all_four_legs_complete_lifecycle: bool = False
    is_incomplete: bool = True
    any_leg_outside_atm_10: bool = False
    missing_phase: str = "NO_ENTRY_DATA"  # NONE | ENTRY_ONLY | DURING_TRADE | BOTH | NO_ENTRY_DATA
    synchronized_timestamps: int = 0
    union_timestamps: int = 0
    sync_ratio_pct: float = 0.0
    total_expected_bars_4legs: int = 0
    total_missing_bars_4legs: int = 0
    total_missing_open_4legs: int = 0
    total_missing_close_4legs: int = 0
    legs: list[LegAuditDetail] = Field(default_factory=list)
    notes: str = ""


class CoverageAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_at_utc: str
    strategy_name: str
    target_dte: int
    time_exit_dte: int
    target_short_delta: float
    wing_width_points: float
    atm_window_limit_steps: int = 10
    min_required_coverage_pct: float
    verdict: str  # PASS | FAIL_INSUFFICIENT_COVERAGE
    verdict_reason: str
    total_expiry_cycles_examined: int
    eligible_entries_with_snapshot: int
    all_four_legs_entry_count: int
    all_four_legs_entry_pct: float
    all_four_legs_complete_count: int
    all_four_legs_complete_pct: float
    incomplete_cycles_count: int
    incomplete_cycles_pct: float
    outside_atm_10_cycles_count: int
    outside_atm_10_cycles_pct: float
    max_strike_distance_from_atm_points: float | None = None
    max_strike_distance_from_atm_steps: int | None = None
    coverage_by_year: list[dict[str, Any]] = Field(default_factory=list)
    coverage_by_delta_range: list[dict[str, Any]] = Field(default_factory=list)
    coverage_by_wing_width: list[dict[str, Any]] = Field(default_factory=list)
    missing_contract_details: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    cycles: list[CycleAuditRecord] = Field(default_factory=list)


def solve_strike_for_delta(
    *,
    forward: float,
    time_to_expiry_years: float,
    sigma: float,
    risk_free_rate: float,
    target_delta: float,
    option_type: OptionType,
    strike_step: int = 50,
) -> float:
    """Solve exact theoretical strike K where Black-76 delta == target_delta, rounded to NIFTY grid."""
    if forward <= 0 or time_to_expiry_years <= 0 or sigma <= 0:
        return float(round(forward / strike_step) * strike_step)
    lo = forward * 0.40
    hi = forward * 1.80

    def obj(k: float) -> float:
        g = black76_greeks(forward, k, time_to_expiry_years, sigma, risk_free_rate, option_type)
        return g.delta - target_delta

    f_lo, f_hi = obj(lo), obj(hi)
    if f_lo * f_hi > 0:
        raw_k = forward
    else:
        raw_k = float(brentq(obj, lo, hi, xtol=0.1, maxiter=100))
    return float(round(raw_k / strike_step) * strike_step)


@dataclass(frozen=True)
class AuditThresholds:
    min_all_four_legs_complete_pct: float = 80.0
    max_leg_missing_bar_pct: float = 5.0
    atm_window_limit_steps: int = 10
    session_open: time = time(9, 15)
    session_close: time = time(15, 29)
    interval_minutes: int = 1


def _expected_bars_in_window(
    calendar: MarketCalendar,
    start_ts: datetime,
    end_date: date,
    thresholds: AuditThresholds,
) -> list[datetime]:
    days = calendar.trading_days_between(start_ts.date(), end_date)
    step = timedelta(minutes=thresholds.interval_minutes)
    out: list[datetime] = []
    for td in days:
        cur = datetime.combine(td, thresholds.session_open)
        close_dt = datetime.combine(td, thresholds.session_close)
        if td == start_ts.date():
            cur = max(cur, start_ts)
        while cur <= close_dt:
            out.append(cur)
            cur += step
    return out


class DataCoverageAuditor:
    """Strict pre-backtest data coverage auditor for NIFTY 45-DTE Iron Condor.

    Never substitutes nearby strikes and never alters 20-delta or 500-pt wing parameters.
    """

    def __init__(
        self,
        calendar: MarketCalendar,
        strategy_cfg: StrategyConfig,
        thresholds: AuditThresholds | None = None,
    ) -> None:
        self.calendar = calendar
        self.strategy_cfg = strategy_cfg
        self.thresholds = thresholds or AuditThresholds()

    def _estimate_atm_iv_at_timestamp(
        self,
        snap_df: pd.DataFrame,
        atm_strike: float,
        spot: float,
        tte_years: float,
    ) -> tuple[float | None, str]:
        """Determine IV strictly from contemporaneous entry snapshot."""
        if snap_df.empty or spot <= 0 or tte_years <= 0:
            return None, "unavailable"
        # Prefer ATM bar vendor_iv / iv column if present and positive
        atm_rows = snap_df.loc[snap_df["strike"] == atm_strike]
        if atm_rows.empty:
            # Nearest available strike at entry timestamp (strictly for IV estimation, NOT strike substitution!)
            idx = (snap_df["strike"] - atm_strike).abs().idxmin()
            atm_rows = snap_df.loc[[idx]]
        iv_col = "iv" if "iv" in atm_rows.columns else ("vendor_iv" if "vendor_iv" in atm_rows.columns else None)
        if iv_col is not None:
            vals = pd.to_numeric(atm_rows[iv_col], errors="coerce").dropna()
            vals = vals[vals > 0]
            if not vals.empty:
                raw_iv = float(vals.median())
                return (raw_iv / 100.0 if raw_iv > 3.0 else raw_iv), f"snapshot_{iv_col}"
        # Fallback: invert Black-76 from ATM close price
        fwd = spot_to_forward(
            spot,
            tte_years,
            self.strategy_cfg.pricing.risk_free_rate,
            self.strategy_cfg.pricing.dividend_yield,
        )
        for row in atm_rows.itertuples(index=False):
            close_px = float(row.close) if not pd.isna(row.close) else 0.0
            opt = OptionType(str(row.option_type))
            inv = implied_volatility_black76(
                market_price=close_px,
                forward=fwd,
                strike=float(row.strike),
                time_to_expiry_years=tte_years,
                risk_free_rate=self.strategy_cfg.pricing.risk_free_rate,
                option_type=opt,
            )
            if inv is not None:
                return inv, "inverted_black76"
        return None, "unavailable"

    def audit(
        self,
        contracts_df: pd.DataFrame,
        *,
        expiries: list[date] | None = None,
        fallback_delta_grid: list[float] | None = None,
        fallback_wing_grid: list[float] | None = None,
    ) -> CoverageAuditReport:
        cfg = self.strategy_cfg
        th = self.thresholds
        strike_step = int(cfg.legs.strike_step)
        target_ce_delta = abs(cfg.legs.short_ce_delta)
        target_pe_delta = -abs(cfg.legs.short_pe_delta)
        ce_wing = float(cfg.legs.long_ce_wing_points)
        pe_wing = float(cfg.legs.long_pe_wing_points)
        delta_grid = fallback_delta_grid or [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
        wing_grid = fallback_wing_grid or [100.0, 200.0, 300.0, 400.0, 500.0]

        work = contracts_df.copy() if not contracts_df.empty else pd.DataFrame()
        if not work.empty:
            work["timestamp"] = pd.to_datetime(work["timestamp"])
            work["trade_date"] = pd.to_datetime(work["timestamp"]).dt.date
            work["expiry_date"] = pd.to_datetime(work["expiry_date"]).dt.date
            work["option_type"] = work["option_type"].astype(str).str.upper()

        if expiries is not None:
            target_expiries = sorted(set(expiries))
        elif not work.empty:
            d_min = work["trade_date"].min()
            d_max = work["expiry_date"].max()
            target_expiries = sorted(
                set(work["expiry_date"].unique()) | set(self.calendar.monthly_expiries_between(d_min, d_max))
            )
        else:
            target_expiries = []

        # Precompute spot lookup by timestamp for lifecycle ATM-distance checks
        spot_by_ts: dict[datetime, float] = {}
        if not work.empty and "spot" in work.columns:
            valid_spots = work.loc[work["spot"].notna() & (work["spot"] > 0), ["timestamp", "spot"]].drop_duplicates("timestamp")
            spot_by_ts = {r.timestamp.to_pydatetime(): float(r.spot) for r in valid_spots.itertuples(index=False)}

        cycles: list[CycleAuditRecord] = []
        delta_diag: dict[float, dict[str, int]] = {d: {"total": 0, "all4_entry": 0, "within_atm10": 0} for d in delta_grid}
        wing_diag: dict[float, dict[str, int]] = {w: {"total": 0, "all4_entry": 0, "within_atm10": 0} for w in wing_grid}
        missing_contract_details: list[dict[str, Any]] = []

        entry_hhmm = cfg.entry.entry_time_ist or "10:00"
        eh, em = map(int, entry_hhmm.split(":"))

        for exp in target_expiries:
            intended_entry = self.calendar.select_entry_date(
                expiry=exp,
                target_dte=cfg.entry.target_calendar_dte,
                fallback=cfg.entry.dte_fallback,
            )
            time_exit_dt = self.calendar.prev_trading_day(
                exp - timedelta(days=cfg.exits.time_exit_calendar_dte), inclusive=True
            )
            entry_dte = self.calendar.calendar_dte(intended_entry, exp)

            if work.empty:
                cycles.append(
                    CycleAuditRecord(
                        expiry_date=exp,
                        intended_entry_date=intended_entry,
                        entry_calendar_dte=entry_dte,
                        time_exit_date=time_exit_dt,
                        year=exp.year,
                        entry_data_present=False,
                        missing_phase="NO_ENTRY_DATA",
                        notes="Dataset is empty",
                    )
                )
                continue

            exp_df = work.loc[work["expiry_date"] == exp]
            entry_day_df = exp_df.loc[exp_df["trade_date"] == intended_entry]
            if entry_day_df.empty:
                cycles.append(
                    CycleAuditRecord(
                        expiry_date=exp,
                        intended_entry_date=intended_entry,
                        entry_calendar_dte=entry_dte,
                        time_exit_date=time_exit_dt,
                        year=exp.year,
                        entry_data_present=False,
                        missing_phase="NO_ENTRY_DATA",
                        notes=f"No option bars for expiry {exp} on intended entry date {intended_entry} (target {cfg.entry.target_calendar_dte} DTE)",
                    )
                )
                continue

            # Exact entry timestamp if available; else nearest bar on intended entry day
            target_ts = datetime.combine(intended_entry, time(eh, em))
            avail_ts = sorted(entry_day_df["timestamp"].unique())
            chosen_ts = min(avail_ts, key=lambda t: abs((t.to_pydatetime() - target_ts).total_seconds()))
            chosen_ts_py = chosen_ts.to_pydatetime()
            snap_df = entry_day_df.loc[entry_day_df["timestamp"] == chosen_ts]

            spots = snap_df["spot"].dropna()
            spots = spots[spots > 0]
            if spots.empty:
                cycles.append(
                    CycleAuditRecord(
                        expiry_date=exp,
                        intended_entry_date=intended_entry,
                        entry_timestamp=chosen_ts_py,
                        entry_calendar_dte=entry_dte,
                        time_exit_date=time_exit_dt,
                        year=exp.year,
                        entry_data_present=False,
                        missing_phase="NO_ENTRY_DATA",
                        notes="Entry snapshot missing valid spot price",
                    )
                )
                continue

            entry_spot = float(spots.median())
            entry_atm = float(round(entry_spot / strike_step) * strike_step)
            tte_years = max(entry_dte / cfg.pricing.calendar_days_per_year, 1.0 / 365.0)
            atm_iv, iv_source = self._estimate_atm_iv_at_timestamp(snap_df, entry_atm, entry_spot, tte_years)

            if atm_iv is None or atm_iv <= 0:
                cycles.append(
                    CycleAuditRecord(
                        expiry_date=exp,
                        intended_entry_date=intended_entry,
                        entry_timestamp=chosen_ts_py,
                        entry_calendar_dte=entry_dte,
                        time_exit_date=time_exit_dt,
                        year=exp.year,
                        entry_data_present=True,
                        entry_spot=round(entry_spot, 2),
                        entry_atm_strike=entry_atm,
                        iv_source=iv_source,
                        missing_phase="NO_ENTRY_DATA",
                        notes="Cannot determine contemporaneous IV for 20-delta strike estimation",
                    )
                )
                continue

            forward = spot_to_forward(
                entry_spot, tte_years, cfg.pricing.risk_free_rate, cfg.pricing.dividend_yield
            )

            # Determine exact theoretical 20-delta strikes strictly from contemporaneous entry timestamp data
            req_short_ce = solve_strike_for_delta(
                forward=forward,
                time_to_expiry_years=tte_years,
                sigma=atm_iv,
                risk_free_rate=cfg.pricing.risk_free_rate,
                target_delta=target_ce_delta,
                option_type=OptionType.CE,
                strike_step=strike_step,
            )
            req_short_pe = solve_strike_for_delta(
                forward=forward,
                time_to_expiry_years=tte_years,
                sigma=atm_iv,
                risk_free_rate=cfg.pricing.risk_free_rate,
                target_delta=target_pe_delta,
                option_type=OptionType.PE,
                strike_step=strike_step,
            )
            req_long_ce = req_short_ce + ce_wing
            req_long_pe = req_short_pe - pe_wing

            # Diagnostic coverage by delta range (holding wing width = 500 pts)
            entry_keys = {
                (str(r.option_type), float(r.strike))
                for r in snap_df.itertuples(index=False)
                if not pd.isna(r.close) and r.close > 0
            }
            for d_val in delta_grid:
                d_ce = solve_strike_for_delta(
                    forward=forward, time_to_expiry_years=tte_years, sigma=atm_iv,
                    risk_free_rate=cfg.pricing.risk_free_rate, target_delta=d_val,
                    option_type=OptionType.CE, strike_step=strike_step,
                )
                d_pe = solve_strike_for_delta(
                    forward=forward, time_to_expiry_years=tte_years, sigma=atm_iv,
                    risk_free_rate=cfg.pricing.risk_free_rate, target_delta=-d_val,
                    option_type=OptionType.PE, strike_step=strike_step,
                )
                d_lce = d_ce + ce_wing
                d_lpe = d_pe - pe_wing
                delta_diag[d_val]["total"] += 1
                if all(k in entry_keys for k in [("CE", d_ce), ("CE", d_lce), ("PE", d_pe), ("PE", d_lpe)]):
                    delta_diag[d_val]["all4_entry"] += 1
                max_step = max(abs(d_lce - entry_atm), abs(d_lpe - entry_atm)) / strike_step
                if max_step <= th.atm_window_limit_steps:
                    delta_diag[d_val]["within_atm10"] += 1

            # Diagnostic coverage by wing width (holding delta = 20)
            for w_val in wing_grid:
                w_lce = req_short_ce + w_val
                w_lpe = req_short_pe - w_val
                wing_diag[w_val]["total"] += 1
                if all(k in entry_keys for k in [("CE", req_short_ce), ("CE", w_lce), ("PE", req_short_pe), ("PE", w_lpe)]):
                    wing_diag[w_val]["all4_entry"] += 1
                max_step = max(abs(w_lce - entry_atm), abs(w_lpe - entry_atm)) / strike_step
                if max_step <= th.atm_window_limit_steps:
                    wing_diag[w_val]["within_atm10"] += 1

            # Expected 1-minute lifecycle grid from entry timestamp -> time_exit_date
            lifecycle_end = min(time_exit_dt, exp_df["trade_date"].max())
            expected_ts = _expected_bars_in_window(self.calendar, chosen_ts_py, lifecycle_end, th)
            expected_set = set(expected_ts)

            leg_specs = [
                ("short_ce", "CE", req_short_ce),
                ("long_ce", "CE", req_long_ce),
                ("short_pe", "PE", req_short_pe),
                ("long_pe", "PE", req_long_pe),
            ]
            leg_details: list[LegAuditDetail] = []
            leg_ts_sets: list[set[datetime]] = []

            for leg_name, opt_short, req_k in leg_specs:
                entry_dist_pts = abs(req_k - entry_atm)
                entry_dist_steps = int(round((req_k - entry_atm) / strike_step))
                out_entry = abs(entry_dist_steps) > th.atm_window_limit_steps

                leg_df = exp_df.loc[
                    (exp_df["option_type"] == opt_short)
                    & (exp_df["strike"] == req_k)
                    & (exp_df["timestamp"] >= chosen_ts)
                    & (exp_df["trade_date"] <= lifecycle_end)
                ]
                obs_entry = not leg_df.loc[leg_df["timestamp"] == chosen_ts].empty
                obs_ts_set = {t.to_pydatetime() for t in leg_df["timestamp"]}
                leg_ts_sets.append(obs_ts_set)
                missing_ts = sorted(expected_set - obs_ts_set)
                missing_open = int((leg_df["open"].isna() | (leg_df["open"] <= 0)).sum()) if not leg_df.empty else 0
                missing_close = int((leg_df["close"].isna() | (leg_df["close"] <= 0)).sum()) if not leg_df.empty else 0
                zero_vol = int((leg_df["volume"] == 0).sum()) if ("volume" in leg_df.columns and not leg_df.empty) else 0

                # Track max distance from contemporaneous ATM across lifecycle
                max_pts = entry_dist_pts
                for ts_slot in expected_ts:
                    sp = spot_by_ts.get(ts_slot)
                    if sp is not None and sp > 0:
                        atm_t = round(sp / strike_step) * strike_step
                        max_pts = max(max_pts, abs(req_k - atm_t))
                max_steps = int(round(max_pts / strike_step))
                out_life = max_steps > th.atm_window_limit_steps

                missing_during = len(missing_ts) > 0
                ld = LegAuditDetail(
                    leg_name=leg_name,
                    option_type=opt_short,
                    required_strike=req_k,
                    entry_offset_from_atm_steps=entry_dist_steps,
                    entry_distance_points=round(entry_dist_pts, 2),
                    outside_atm_plus_minus_10_at_entry=out_entry,
                    available_at_entry=obs_entry,
                    missing_at_entry=not obs_entry,
                    missing_during_trade=missing_during,
                    max_distance_from_atm_steps=max_steps,
                    max_distance_points=round(max_pts, 2),
                    outside_atm_plus_minus_10_during_trade=out_life,
                    expected_bars=len(expected_ts),
                    observed_bars=len(obs_ts_set),
                    missing_bars=len(missing_ts),
                    missing_open_prices=missing_open,
                    missing_close_prices=missing_close,
                    zero_volume_bars=zero_vol,
                    sample_missing_timestamps=[t.isoformat() for t in missing_ts[:5]],
                )
                leg_details.append(ld)
                if not obs_entry or missing_during:
                    missing_contract_details.append(
                        {
                            "expiry_date": exp.isoformat(),
                            "entry_date": intended_entry.isoformat(),
                            "leg_name": leg_name,
                            "contract": f"{cfg.underlying}|{exp.isoformat()}|{int(req_k)}|{opt_short}",
                            "entry_offset_steps": entry_dist_steps,
                            "outside_atm_10": out_entry or out_life,
                            "missing_at_entry": not obs_entry,
                            "missing_bars": len(missing_ts),
                            "expected_bars": len(expected_ts),
                            "sample_missing_timestamps": ld.sample_missing_timestamps,
                        }
                    )

            all4_entry = all(l.available_at_entry for l in leg_details)
            all_missing_entry = any(l.missing_at_entry for l in leg_details)
            any_missing_during = any(l.missing_during_trade for l in leg_details)
            if all_missing_entry and any_missing_during:
                phase = "BOTH"
            elif all_missing_entry:
                phase = "ENTRY_ONLY"
            elif any_missing_during:
                phase = "DURING_TRADE"
            else:
                phase = "NONE"

            union_ts = set().union(*leg_ts_sets) if leg_ts_sets else set()
            sync_ts = set.intersection(*leg_ts_sets) if leg_ts_sets else set()
            sync_pct = (len(sync_ts) / len(union_ts) * 100.0) if union_ts else 0.0

            total_exp_bars = sum(l.expected_bars for l in leg_details)
            total_miss_bars = sum(l.missing_bars for l in leg_details)
            miss_pct = (total_miss_bars / total_exp_bars * 100.0) if total_exp_bars > 0 else 100.0
            all4_complete = all4_entry and (miss_pct <= th.max_leg_missing_bar_pct) and all(
                (l.missing_open_prices == 0 and l.missing_close_prices == 0) for l in leg_details
            )

            max_entry_pts = max(l.entry_distance_points for l in leg_details)
            max_entry_steps = max(abs(l.entry_offset_from_atm_steps) for l in leg_details)
            max_life_pts = max((l.max_distance_points or 0.0) for l in leg_details)
            max_life_steps = max((l.max_distance_from_atm_steps or 0) for l in leg_details)

            cycles.append(
                CycleAuditRecord(
                    expiry_date=exp,
                    intended_entry_date=intended_entry,
                    entry_timestamp=chosen_ts_py,
                    entry_calendar_dte=entry_dte,
                    time_exit_date=time_exit_dt,
                    year=exp.year,
                    entry_data_present=True,
                    entry_spot=round(entry_spot, 2),
                    entry_atm_strike=entry_atm,
                    entry_atm_iv=round(atm_iv, 4),
                    iv_source=iv_source,
                    short_ce_strike=req_short_ce,
                    long_ce_strike=req_long_ce,
                    short_pe_strike=req_short_pe,
                    long_pe_strike=req_long_pe,
                    max_entry_distance_points=max_entry_pts,
                    max_entry_distance_steps=max_entry_steps,
                    max_lifecycle_distance_points=max_life_pts,
                    max_lifecycle_distance_steps=max_life_steps,
                    all_four_legs_at_entry=all4_entry,
                    all_four_legs_complete_lifecycle=all4_complete,
                    is_incomplete=not all4_complete,
                    any_leg_outside_atm_10=any(
                        l.outside_atm_plus_minus_10_at_entry or l.outside_atm_plus_minus_10_during_trade
                        for l in leg_details
                    ),
                    missing_phase=phase,
                    synchronized_timestamps=len(sync_ts),
                    union_timestamps=len(union_ts),
                    sync_ratio_pct=round(sync_pct, 2),
                    total_expected_bars_4legs=total_exp_bars,
                    total_missing_bars_4legs=total_miss_bars,
                    total_missing_open_4legs=sum(l.missing_open_prices for l in leg_details),
                    total_missing_close_4legs=sum(l.missing_close_prices for l in leg_details),
                    legs=leg_details,
                )
            )

        total_cycles = len(cycles)
        eligible = [c for c in cycles if c.entry_data_present and c.short_ce_strike is not None]
        n_elig = len(eligible)
        n_all4_entry = sum(1 for c in eligible if c.all_four_legs_at_entry)
        n_all4_complete = sum(1 for c in eligible if c.all_four_legs_complete_lifecycle)
        n_incomplete = total_cycles - n_all4_complete
        n_out10 = sum(1 for c in eligible if c.any_leg_outside_atm_10)

        denom = max(n_elig, 1)
        all4_entry_pct = (n_all4_entry / denom * 100.0) if n_elig else 0.0
        all4_complete_pct = (n_all4_complete / denom * 100.0) if n_elig else 0.0
        incomplete_pct = (n_incomplete / total_cycles * 100.0) if total_cycles else 100.0
        out10_pct = (n_out10 / denom * 100.0) if n_elig else 0.0

        max_pts_overall = max((c.max_lifecycle_distance_points or 0.0) for c in eligible) if eligible else None
        max_steps_overall = max((c.max_lifecycle_distance_steps or 0) for c in eligible) if eligible else None

        # Coverage by year
        years = sorted({c.year for c in cycles})
        by_year = []
        for y in years:
            yc = [c for c in cycles if c.year == y]
            ye = [c for c in yc if c.entry_data_present and c.short_ce_strike is not None]
            y_all4 = sum(1 for c in ye if c.all_four_legs_at_entry)
            y_comp = sum(1 for c in ye if c.all_four_legs_complete_lifecycle)
            by_year.append(
                {
                    "year": y,
                    "cycles": len(yc),
                    "eligible_entries": len(ye),
                    "all4_entry_pct": round(y_all4 / len(ye) * 100.0, 2) if ye else 0.0,
                    "all4_complete_pct": round(y_comp / len(ye) * 100.0, 2) if ye else 0.0,
                    "outside_atm10_count": sum(1 for c in ye if c.any_leg_outside_atm_10),
                }
            )

        by_delta = [
            {
                "short_delta": d,
                "eligible_cycles": v["total"],
                "all4_at_entry_pct": round(v["all4_entry"] / v["total"] * 100.0, 2) if v["total"] else 0.0,
                "within_atm10_pct": round(v["within_atm10"] / v["total"] * 100.0, 2) if v["total"] else 0.0,
            }
            for d, v in delta_diag.items()
        ]
        by_wing = [
            {
                "wing_width_points": w,
                "eligible_cycles": v["total"],
                "all4_at_entry_pct": round(v["all4_entry"] / v["total"] * 100.0, 2) if v["total"] else 0.0,
                "within_atm10_pct": round(v["within_atm10"] / v["total"] * 100.0, 2) if v["total"] else 0.0,
            }
            for w, v in wing_diag.items()
        ]

        # Verdict strictly enforces required coverage threshold
        if n_elig == 0:
            verdict = "FAIL_INSUFFICIENT_COVERAGE"
            reason = (
                "No eligible 45-DTE monthly entry snapshots were found in the dataset "
                f"(0 / {total_cycles} cycles)."
            )
        elif all4_complete_pct < th.min_all_four_legs_complete_pct:
            verdict = "FAIL_INSUFFICIENT_COVERAGE"
            reason = (
                f"Complete 4-leg lifecycle coverage is {all4_complete_pct:.2f}% "
                f"({n_all4_complete}/{n_elig} eligible cycles), below required threshold "
                f"{th.min_all_four_legs_complete_pct:.2f}%. "
                f"{n_out10}/{n_elig} eligible cycles require strikes outside ATM±{th.atm_window_limit_steps}."
            )
        else:
            verdict = "PASS"
            reason = (
                f"Complete 4-leg coverage {all4_complete_pct:.2f}% meets threshold "
                f"{th.min_all_four_legs_complete_pct:.2f}%."
            )

        recommendations = []
        if verdict != "PASS":
            recommendations = [
                "DhanHQ /v2/charts/rollingoption is empirically capped at ATM±10 (±500 pts), which cannot hold 45-DTE 20-delta short strikes plus 500-pt protective wings.",
                "Investigate full-chain historical expired NIFTY options archives: (a) NSE F&O Bhavcopy (free EOD full-strike chains for daily backtesting & verification), or (b) licensed commercial 1-minute full-chain vendors (e.g., Global Datafeeds, TrueData, Breeze/ICICI historical archives, or NSE Data & Analytics / DotEx).",
                "Do NOT modify 20-delta or 500-pt wing parameters silently; create a separate explicitly named research variant only if you choose to study closer-to-ATM / narrower structures within ATM±10.",
            ]

        return CoverageAuditReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            strategy_name=cfg.strategy_name,
            target_dte=cfg.entry.target_calendar_dte,
            time_exit_dte=cfg.exits.time_exit_calendar_dte,
            target_short_delta=target_ce_delta,
            wing_width_points=ce_wing,
            atm_window_limit_steps=th.atm_window_limit_steps,
            min_required_coverage_pct=th.min_all_four_legs_complete_pct,
            verdict=verdict,
            verdict_reason=reason,
            total_expiry_cycles_examined=total_cycles,
            eligible_entries_with_snapshot=n_elig,
            all_four_legs_entry_count=n_all4_entry,
            all_four_legs_entry_pct=round(all4_entry_pct, 2),
            all_four_legs_complete_count=n_all4_complete,
            all_four_legs_complete_pct=round(all4_complete_pct, 2),
            incomplete_cycles_count=n_incomplete,
            incomplete_cycles_pct=round(incomplete_pct, 2),
            outside_atm_10_cycles_count=n_out10,
            outside_atm_10_cycles_pct=round(out10_pct, 2),
            max_strike_distance_from_atm_points=max_pts_overall,
            max_strike_distance_from_atm_steps=max_steps_overall,
            coverage_by_year=by_year,
            coverage_by_delta_range=by_delta,
            coverage_by_wing_width=by_wing,
            missing_contract_details=missing_contract_details[:200],
            recommendations=recommendations,
            cycles=cycles,
        )

    def write_report(self, report: CoverageAuditReport, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "data_coverage_audit.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        lines = [
            f"# Data Coverage Audit: `{report.strategy_name}`",
            "",
            f"## Verdict: **`{report.verdict}`**",
            f"{report.verdict_reason}",
            "",
            "## Strategy Parameters Audited (unchanged)",
            f"- Entry: ~{report.target_dte} calendar DTE | Time exit: {report.time_exit_dte} calendar DTE",
            f"- Short strikes: ±{report.target_short_delta:.2f} delta | Wings: ±{report.wing_width_points:.0f} pts",
            f"- ATM±{report.atm_window_limit_steps} rolling window limit: ±{report.atm_window_limit_steps * 50} pts",
            "",
            "## Summary",
            f"- **Total expiry cycles examined:** {report.total_expiry_cycles_examined}",
            f"- **Eligible entries (entry snapshot found):** {report.eligible_entries_with_snapshot}",
            f"- **All 4 legs available at entry:** {report.all_four_legs_entry_count} ({report.all_four_legs_entry_pct:.2f}%)",
            f"- **All 4 legs complete lifecycle:** {report.all_four_legs_complete_count} ({report.all_four_legs_complete_pct:.2f}%)",
            f"- **Incomplete / unusable cycles:** {report.incomplete_cycles_count} ({report.incomplete_cycles_pct:.2f}%)",
            f"- **Cycles requiring strikes outside ATM±10:** {report.outside_atm_10_cycles_count} ({report.outside_atm_10_cycles_pct:.2f}%)",
            f"- **Max strike distance from ATM:** {report.max_strike_distance_from_atm_points} pts (ATM±{report.max_strike_distance_from_atm_steps})",
            "",
            "## Coverage by Year",
            "| Year | Cycles | Eligible | All 4 Entry % | All 4 Complete % | Outside ATM±10 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in report.coverage_by_year:
            lines.append(
                f"| {row['year']} | {row['cycles']} | {row['eligible_entries']} | "
                f"{row['all4_entry_pct']:.2f}% | {row['all4_complete_pct']:.2f}% | {row['outside_atm10_count']} |"
            )

        lines.extend(
            [
                "",
                "## Coverage by Delta Range (Diagnostic — Wing = 500 pts)",
                "| Short Delta | Eligible Cycles | All 4 At Entry % | Within ATM±10 % |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for row in report.coverage_by_delta_range:
            lines.append(
                f"| {row['short_delta']:.2f} | {row['eligible_cycles']} | "
                f"{row['all4_at_entry_pct']:.2f}% | {row['within_atm10_pct']:.2f}% |"
            )

        lines.extend(
            [
                "",
                "## Coverage by Wing Width (Diagnostic — Short Delta = 0.20)",
                "| Wing Width (pts) | Eligible Cycles | All 4 At Entry % | Within ATM±10 % |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for row in report.coverage_by_wing_width:
            lines.append(
                f"| {row['wing_width_points']:.0f} | {row['eligible_cycles']} | "
                f"{row['all4_at_entry_pct']:.2f}% | {row['within_atm10_pct']:.2f}% |"
            )

        if report.missing_contract_details:
            lines.extend(["", "## Missing Contract Details (up to 25 shown)"])
            for mc in report.missing_contract_details[:25]:
                lines.append(
                    f"- `{mc['contract']}` ({mc['leg_name']}, offset `{mc['entry_offset_steps']:+d}`, "
                    f"missing_at_entry={mc['missing_at_entry']}, missing_bars={mc['missing_bars']}/{mc['expected_bars']}, "
                    f"outside_ATM10={mc['outside_atm_10']})"
                )

        if report.recommendations:
            lines.extend(["", "## Recommendations"])
            for rec in report.recommendations:
                lines.append(f"- {rec}")

        (out / "data_coverage_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out
