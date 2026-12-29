"""Configurable Iron Condor construction engine with full entry-attempt audit trail.

Operates strictly on a single entry-timestamp snapshot (zero look-ahead bias).
Produces an `ICEntryAuditRecord` for every attempted entry — both approved and rejected.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from nifty_research.core.enums import OptionType
from nifty_research.pricing.black76 import (
    black76_greeks,
    estimate_forward_put_call_parity,
    implied_volatility_black76,
    spot_to_forward,
)
from nifty_research.pricing.european_greeks import (
    PricingAssumptions,
    bsm_greeks,
    compute_time_to_expiry_years,
    implied_volatility_bsm,
)


class ICConstructionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    short_delta: float = 0.20                  # Absolute delta target in (0, 1)
    delta_tolerance: float = 0.05              # Max | |delta| - short_delta |
    wing_width_points: float = 500.0           # Exact distance to protective long leg
    strike_step: int = 50
    min_credit_points: float = 0.0             # Reject entry if gross mid/close net credit < min
    min_option_premium: float = 0.5            # Reject near-zero penny premiums
    min_liquidity_volume: float = 0.0          # Min traded volume per leg (0 = disabled)
    min_liquidity_oi: float = 0.0              # Min open interest per leg (0 = disabled)
    max_bid_ask_spread_pct: float | None = None  # Checked only if bid & ask quote columns exist
    pricing: PricingAssumptions = Field(default_factory=PricingAssumptions)


class LegSelectionAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    leg_name: str
    option_type: str
    strike: float
    premium: float
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    calculated_iv: float | None = None
    vendor_iv: float | None = None
    iv_diff: float | None = None
    volume: float = 0.0
    oi: float = 0.0
    bid_ask_spread_pct: float | None = None
    greek_source: str = "unavailable"


class ICEntryAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_timestamp: str
    trade_date: str
    expiry_date: str
    calendar_dte: int
    time_to_expiry_years: float
    spot: float | None = None
    forward_price: float | None = None
    atm_strike: float | None = None
    pricing_model: str
    greek_source: str
    assumptions: dict[str, Any] = Field(default_factory=dict)
    eligible: bool
    rejection_reason: str | None = None
    rejection_detail: str = ""
    short_ce_strike: float | None = None
    long_ce_strike: float | None = None
    short_pe_strike: float | None = None
    long_pe_strike: float | None = None
    short_ce_delta: float | None = None
    short_pe_delta: float | None = None
    short_ce_iv: float | None = None
    short_pe_iv: float | None = None
    net_credit_points: float | None = None
    max_expiry_loss_points: float | None = None
    bid_ask_check_status: str = "skipped_no_quotes"
    legs: list[LegSelectionAudit] = Field(default_factory=list)


def _parse_hhmm(hhmm: str) -> time:
    h, m = map(int, hhmm.split(":"))
    return time(h, m)


class IronCondorConstructor:
    """Constructs and audits 4-leg NIFTY iron condors using ONLY entry-timestamp data."""

    def __init__(self, config: ICConstructionConfig) -> None:
        self.config = config

    def construct(
        self,
        snapshot_df: pd.DataFrame,
        *,
        entry_timestamp: datetime,
        expiry_date: date,
    ) -> ICEntryAuditRecord:
        cfg = self.config
        p_cfg = cfg.pricing
        close_t = _parse_hhmm(p_cfg.expiry_close_time_ist)
        tte = compute_time_to_expiry_years(entry_timestamp, expiry_date, expiry_close_time=close_t)
        cal_dte = (expiry_date - entry_timestamp.date()).days
        base_assumptions = p_cfg.model_dump(mode="json")

        def _reject(
            reason: str,
            detail: str,
            *,
            spot_val: float | None = None,
            fwd_val: float | None = None,
            atm_val: float | None = None,
            greek_src: str = "unavailable",
            legs: list[LegSelectionAudit] | None = None,
            net_credit: float | None = None,
            bid_ask_status: str = "skipped_no_quotes",
        ) -> ICEntryAuditRecord:
            rec = ICEntryAuditRecord(
                entry_timestamp=entry_timestamp.isoformat(),
                trade_date=entry_timestamp.date().isoformat(),
                expiry_date=expiry_date.isoformat(),
                calendar_dte=cal_dte,
                time_to_expiry_years=round(tte, 6),
                spot=round(spot_val, 2) if spot_val is not None else None,
                forward_price=round(fwd_val, 2) if fwd_val is not None else None,
                atm_strike=atm_val,
                pricing_model=p_cfg.model,
                greek_source=greek_src,
                assumptions=base_assumptions,
                eligible=False,
                rejection_reason=reason,
                rejection_detail=detail,
                bid_ask_check_status=bid_ask_status,
                legs=legs or [],
                net_credit_points=round(net_credit, 4) if net_credit is not None else None,
            )
            return rec

        if snapshot_df.empty:
            return _reject("MISSING_OPTION_CHAIN", "Entry snapshot contains zero option rows")

        if tte <= 0:
            return _reject("EXPIRED_OR_ZERO_TTE", f"Non-positive time to expiry ({tte:.6f} yrs)")

        spots = pd.to_numeric(snapshot_df["spot"], errors="coerce").dropna() if "spot" in snapshot_df.columns else pd.Series(dtype=float)
        spots = spots[spots > 0]
        if spots.empty:
            return _reject("MISSING_SPOT", "No valid positive spot price at entry timestamp")
        spot = float(spots.median())
        atm_strike = float(round(spot / cfg.strike_step) * cfg.strike_step)

        has_quotes = "bid" in snapshot_df.columns and "ask" in snapshot_df.columns
        bid_ask_status = "checked" if (has_quotes and cfg.max_bid_ask_spread_pct is not None) else "skipped_no_quotes"

        # Choose mark price column (close preferred; fallback to settlement_price if close<=0 on zero-vol EOD)
        work = snapshot_df.copy()
        work["option_type"] = work["option_type"].astype(str).str.upper()
        work["strike"] = pd.to_numeric(work["strike"], errors="coerce")
        work["calc_close"] = pd.to_numeric(work["close"], errors="coerce")
        if "settlement_price" in work.columns:
            settle = pd.to_numeric(work["settlement_price"], errors="coerce")
            work["calc_px"] = work["calc_close"].where(work["calc_close"] > 0, settle)
        else:
            work["calc_px"] = work["calc_close"]
        work["calc_vol"] = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0) if "volume" in work.columns else 0.0
        work["calc_oi"] = pd.to_numeric(work["oi"], errors="coerce").fillna(0.0) if "oi" in work.columns else 0.0

        iv_col = "iv" if "iv" in work.columns else ("vendor_iv" if "vendor_iv" in work.columns else None)

        # Determine forward price & explicit Greek provenance label
        if p_cfg.model == "black76":
            calls = {float(r.strike): float(r.calc_px) for r in work.itertuples(index=False) if r.option_type == "CE" and not pd.isna(r.calc_px) and r.calc_px > 0}
            puts = {float(r.strike): float(r.calc_px) for r in work.itertuples(index=False) if r.option_type == "PE" and not pd.isna(r.calc_px) and r.calc_px > 0}
            pairs = [(k, calls[k], puts[k]) for k in sorted(set(calls) & set(puts))]
            fwd_parity = (
                estimate_forward_put_call_parity(pairs, tte, p_cfg.risk_free_rate)
                if p_cfg.use_put_call_parity_forward and pairs
                else None
            )
            if fwd_parity is not None and fwd_parity > 0:
                forward = fwd_parity
                greek_source = "calculated_black76_parity"
            else:
                forward = spot_to_forward(spot, tte, p_cfg.risk_free_rate, p_cfg.dividend_yield)
                greek_source = "calculated_black76_cost_of_carry"
        else:
            forward = spot_to_forward(spot, tte, p_cfg.risk_free_rate, p_cfg.dividend_yield)
            greek_source = "calculated_bsm_spot"

        # Calculate IV & Greeks strictly from this timestamp's data
        enriched_rows: list[dict[str, Any]] = []
        for row in work.itertuples(index=False):
            strike = float(row.strike) if not pd.isna(row.strike) else float("nan")
            px = float(row.calc_px) if not pd.isna(row.calc_px) else float("nan")
            if math.isnan(strike) or strike <= 0 or math.isnan(px) or px <= 0:
                continue
            opt = OptionType(row.option_type)
            vendor_iv = None
            if iv_col is not None:
                raw_viv = getattr(row, iv_col, None)
                if raw_viv is not None and not pd.isna(raw_viv) and float(raw_viv) > 0:
                    v_f = float(raw_viv)
                    vendor_iv = v_f / 100.0 if v_f > 3.0 else v_f

            if p_cfg.model == "black76":
                calc_iv = implied_volatility_black76(
                    px, forward, strike, tte, p_cfg.risk_free_rate, opt,
                    min_iv=p_cfg.min_iv, max_iv=p_cfg.max_iv,
                )
                g = (
                    black76_greeks(forward, strike, tte, calc_iv, p_cfg.risk_free_rate, opt)
                    if calc_iv is not None
                    else None
                )
            else:
                calc_iv = implied_volatility_bsm(
                    px, spot, strike, tte, p_cfg.risk_free_rate, p_cfg.dividend_yield, opt,
                    min_iv=p_cfg.min_iv, max_iv=p_cfg.max_iv,
                )
                g = (
                    bsm_greeks(spot, strike, tte, calc_iv, p_cfg.risk_free_rate, p_cfg.dividend_yield, opt)
                    if calc_iv is not None
                    else None
                )

            spread_pct = None
            if has_quotes:
                bid = getattr(row, "bid", None)
                ask = getattr(row, "ask", None)
                if bid is not None and ask is not None and not pd.isna(bid) and not pd.isna(ask):
                    mid = 0.5 * (float(bid) + float(ask))
                    if mid > 0 and float(ask) >= float(bid):
                        spread_pct = (float(ask) - float(bid)) / mid * 100.0

            enriched_rows.append(
                {
                    "option_type": row.option_type,
                    "strike": strike,
                    "premium": px,
                    "volume": float(row.calc_vol),
                    "oi": float(row.calc_oi),
                    "vendor_iv": vendor_iv,
                    "calculated_iv": calc_iv,
                    "iv_diff": (calc_iv - vendor_iv) if (calc_iv is not None and vendor_iv is not None) else None,
                    "delta": g.delta if g else None,
                    "gamma": g.gamma if g else None,
                    "theta": g.theta if g else None,
                    "vega": g.vega if g else None,
                    "bid_ask_spread_pct": spread_pct,
                }
            )

        by_key = {(r["option_type"], round(r["strike"], 2)): r for r in enriched_rows}

        def _eligible_short(opt_str: str) -> list[dict[str, Any]]:
            rows = [
                r for r in enriched_rows
                if r["option_type"] == opt_str
                and r["delta"] is not None
                and r["premium"] >= cfg.min_option_premium
            ]
            # Restrict to OTM relative to spot
            otm = [r for r in rows if (r["strike"] > spot if opt_str == "CE" else r["strike"] < spot)]
            return otm if otm else rows

        ce_cands = _eligible_short("CE")
        pe_cands = _eligible_short("PE")
        if not ce_cands or not pe_cands:
            return _reject(
                "INVALID_GREEKS",
                f"Insufficient valid calculated Greeks candidates (CE={len(ce_cands)}, PE={len(pe_cands)})",
                spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                bid_ask_status=bid_ask_status,
            )

        # Deterministic tie-break: further OTM wins (higher strike for CE, lower strike for PE)
        target_ce = abs(cfg.short_delta)
        target_pe = -abs(cfg.short_delta)
        short_ce = min(ce_cands, key=lambda r: (round(abs(r["delta"] - target_ce), 10), -r["strike"]))
        short_pe = min(pe_cands, key=lambda r: (round(abs(r["delta"] - target_pe), 10), r["strike"]))

        ce_err = abs(short_ce["delta"] - target_ce)
        pe_err = abs(short_pe["delta"] - target_pe)
        if ce_err > cfg.delta_tolerance or pe_err > cfg.delta_tolerance:
            return _reject(
                "DELTA_TOLERANCE_EXCEEDED",
                f"Closest strikes exceed delta_tolerance={cfg.delta_tolerance:.4f} "
                f"(CE {short_ce['strike']} Δ={short_ce['delta']:.4f}, err={ce_err:.4f}; "
                f"PE {short_pe['strike']} Δ={short_pe['delta']:.4f}, err={pe_err:.4f})",
                spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                bid_ask_status=bid_ask_status,
            )

        # Exact protective wings (NEVER substitute nearby strikes)
        req_lce = short_ce["strike"] + cfg.wing_width_points
        req_lpe = short_pe["strike"] - cfg.wing_width_points
        long_ce = by_key.get(("CE", round(req_lce, 2)))
        long_pe = by_key.get(("PE", round(req_lpe, 2)))

        if long_ce is None or long_pe is None:
            missing = []
            if long_ce is None:
                missing.append(f"CE {req_lce:.0f}")
            if long_pe is None:
                missing.append(f"PE {req_lpe:.0f}")
            return _reject(
                "MISSING_LONG_WING",
                f"Required protective wing strike(s) absent: {', '.join(missing)}",
                spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                bid_ask_status=bid_ask_status,
            )

        def _to_audit_leg(name: str, r: dict[str, Any]) -> LegSelectionAudit:
            return LegSelectionAudit(
                leg_name=name,
                option_type=r["option_type"],
                strike=r["strike"],
                premium=round(r["premium"], 4),
                delta=round(r["delta"], 6) if r["delta"] is not None else None,
                gamma=round(r["gamma"], 8) if r["gamma"] is not None else None,
                theta=round(r["theta"], 4) if r["theta"] is not None else None,
                vega=round(r["vega"], 4) if r["vega"] is not None else None,
                calculated_iv=round(r["calculated_iv"], 6) if r["calculated_iv"] is not None else None,
                vendor_iv=round(r["vendor_iv"], 6) if r["vendor_iv"] is not None else None,
                iv_diff=round(r["iv_diff"], 6) if r["iv_diff"] is not None else None,
                volume=r["volume"],
                oi=r["oi"],
                bid_ask_spread_pct=round(r["bid_ask_spread_pct"], 4) if r["bid_ask_spread_pct"] is not None else None,
                greek_source=greek_source if r["delta"] is not None else "unavailable",
            )

        audit_legs = [
            _to_audit_leg("short_ce", short_ce),
            _to_audit_leg("long_ce", long_ce),
            _to_audit_leg("short_pe", short_pe),
            _to_audit_leg("long_pe", long_pe),
        ]
        net_credit = (short_ce["premium"] + short_pe["premium"]) - (long_ce["premium"] + long_pe["premium"])

        # Minimum premium check on protective wings too
        for leg in audit_legs:
            if leg.premium < cfg.min_option_premium:
                return _reject(
                    "MIN_PREMIUM_NOT_MET",
                    f"{leg.leg_name} ({leg.option_type} {leg.strike:.0f}) premium {leg.premium:.2f} < {cfg.min_option_premium}",
                    spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                    legs=audit_legs, net_credit=net_credit, bid_ask_status=bid_ask_status,
                )

        # Liquidity filters (volume & OI)
        for leg in audit_legs:
            if cfg.min_liquidity_volume > 0 and leg.volume < cfg.min_liquidity_volume:
                return _reject(
                    "MIN_VOLUME_NOT_MET",
                    f"{leg.leg_name} volume {leg.volume:.0f} < {cfg.min_liquidity_volume:.0f}",
                    spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                    legs=audit_legs, net_credit=net_credit, bid_ask_status=bid_ask_status,
                )
            if cfg.min_liquidity_oi > 0 and leg.oi < cfg.min_liquidity_oi:
                return _reject(
                    "MIN_OI_NOT_MET",
                    f"{leg.leg_name} OI {leg.oi:.0f} < {cfg.min_liquidity_oi:.0f}",
                    spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                    legs=audit_legs, net_credit=net_credit, bid_ask_status=bid_ask_status,
                )

        # Bid-ask spread filter (only when quotes exist)
        if has_quotes and cfg.max_bid_ask_spread_pct is not None:
            for leg in audit_legs:
                if leg.bid_ask_spread_pct is not None and leg.bid_ask_spread_pct > cfg.max_bid_ask_spread_pct:
                    return _reject(
                        "BID_ASK_SPREAD_EXCEEDED",
                        f"{leg.leg_name} spread {leg.bid_ask_spread_pct:.2f}% > {cfg.max_bid_ask_spread_pct:.2f}%",
                        spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                        legs=audit_legs, net_credit=net_credit, bid_ask_status=bid_ask_status,
                    )

        # Minimum credit check
        if net_credit <= 0 or net_credit < cfg.min_credit_points:
            return _reject(
                "MIN_CREDIT_NOT_MET",
                f"Net credit {net_credit:.2f} pts < min_credit_points {cfg.min_credit_points:.2f}",
                spot_val=spot, fwd_val=forward, atm_val=atm_strike, greek_src=greek_source,
                legs=audit_legs, net_credit=net_credit, bid_ask_status=bid_ask_status,
            )

        return ICEntryAuditRecord(
            entry_timestamp=entry_timestamp.isoformat(),
            trade_date=entry_timestamp.date().isoformat(),
            expiry_date=expiry_date.isoformat(),
            calendar_dte=cal_dte,
            time_to_expiry_years=round(tte, 6),
            spot=round(spot, 2),
            forward_price=round(forward, 2),
            atm_strike=atm_strike,
            pricing_model=p_cfg.model,
            greek_source=greek_source,
            assumptions=base_assumptions,
            eligible=True,
            short_ce_strike=short_ce["strike"],
            long_ce_strike=long_ce["strike"],
            short_pe_strike=short_pe["strike"],
            long_pe_strike=long_pe["strike"],
            short_ce_delta=round(short_ce["delta"], 6),
            short_pe_delta=round(short_pe["delta"], 6),
            short_ce_iv=round(short_ce["calculated_iv"], 6) if short_ce["calculated_iv"] is not None else None,
            short_pe_iv=round(short_pe["calculated_iv"], 6) if short_pe["calculated_iv"] is not None else None,
            net_credit_points=round(net_credit, 4),
            max_expiry_loss_points=round(max(0.0, cfg.wing_width_points - net_credit), 4),
            bid_ask_check_status=bid_ask_status,
            legs=audit_legs,
        )
