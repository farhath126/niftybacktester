from __future__ import annotations

from dataclasses import dataclass

from nifty_research.core.config import LegsConfig, PricingConfig
from nifty_research.core.enums import OptionType, SkipReason
from nifty_research.core.models import FixedContractBar
from nifty_research.pricing.black76 import (
    black76_greeks,
    estimate_forward_put_call_parity,
    implied_volatility_black76,
    spot_to_forward,
)


@dataclass(frozen=True)
class SelectedIronCondorLegs:
    short_ce: FixedContractBar
    long_ce: FixedContractBar
    short_pe: FixedContractBar
    long_pe: FixedContractBar
    forward_price: float


def enrich_chain_greeks(
    chain: list[FixedContractBar],
    time_to_expiry_years: float,
    pricing_cfg: PricingConfig,
) -> tuple[list[FixedContractBar], float | None]:
    """Compute implied forward (via parity when available), IV, and Black-76 Greeks for a snapshot."""
    if not chain:
        return [], None

    spot = chain[0].spot
    if spot <= 0:
        return chain, None

    calls_by_strike = {b.strike: b.close for b in chain if b.option_type == OptionType.CE and b.close > 0}
    puts_by_strike = {b.strike: b.close for b in chain if b.option_type == OptionType.PE and b.close > 0}
    common_strikes = sorted(set(calls_by_strike) & set(puts_by_strike))
    pairs = [(k, calls_by_strike[k], puts_by_strike[k]) for k in common_strikes]

    forward = None
    if pricing_cfg.use_put_call_parity_forward and pairs:
        forward = estimate_forward_put_call_parity(
            pairs, time_to_expiry_years, pricing_cfg.risk_free_rate
        )
    if forward is None or forward <= 0:
        forward = spot_to_forward(
            spot, time_to_expiry_years, pricing_cfg.risk_free_rate, pricing_cfg.dividend_yield
        )

    enriched: list[FixedContractBar] = []
    for bar in chain:
        iv = implied_volatility_black76(
            market_price=bar.close,
            forward=forward,
            strike=bar.strike,
            time_to_expiry_years=time_to_expiry_years,
            risk_free_rate=pricing_cfg.risk_free_rate,
            option_type=bar.option_type,
            min_iv=pricing_cfg.min_iv,
            max_iv=pricing_cfg.max_iv,
        )
        if iv is None and bar.vendor_iv is not None and pricing_cfg.min_iv <= bar.vendor_iv <= pricing_cfg.max_iv:
            iv = bar.vendor_iv

        if iv is not None:
            g = black76_greeks(
                forward=forward,
                strike=bar.strike,
                time_to_expiry_years=time_to_expiry_years,
                sigma=iv,
                risk_free_rate=pricing_cfg.risk_free_rate,
                option_type=bar.option_type,
            )
            enriched.append(
                bar.model_copy(
                    update={
                        "forward_price": forward,
                        "computed_iv": iv,
                        "delta": g.delta,
                        "gamma": g.gamma,
                        "theta": g.theta,
                        "vega": g.vega,
                    }
                )
            )
        else:
            enriched.append(bar.model_copy(update={"forward_price": forward}))
    return enriched, forward


def select_iron_condor_legs(
    chain: list[FixedContractBar],
    legs_cfg: LegsConfig,
    pricing_cfg: PricingConfig,
    time_to_expiry_years: float,
) -> tuple[SelectedIronCondorLegs | None, SkipReason | None, str]:
    """Deterministically select 4 iron condor legs from a single expiry snapshot."""
    if not chain:
        return None, SkipReason.MISSING_OPTION_CHAIN, "Empty option chain snapshot"

    spot = chain[0].spot
    if spot <= 0:
        return None, SkipReason.MISSING_SPOT, f"Invalid spot price: {spot}"

    enriched, forward = enrich_chain_greeks(chain, time_to_expiry_years, pricing_cfg)
    assert forward is not None

    def _eligible(opt_type: OptionType) -> list[FixedContractBar]:
        rows = [
            b for b in enriched
            if b.option_type == opt_type
            and b.close >= legs_cfg.min_option_price
            and b.delta is not None
            and (not legs_cfg.require_positive_volume or b.volume > 0)
        ]
        # Prefer OTM strikes relative to forward
        if opt_type == OptionType.CE:
            otm = [b for b in rows if b.strike > spot]
        else:
            otm = [b for b in rows if b.strike < spot]
        return otm if otm else rows

    calls = _eligible(OptionType.CE)
    puts = _eligible(OptionType.PE)
    if not calls or not puts:
        return (
            None,
            SkipReason.INVALID_GREEKS,
            f"Insufficient valid Greeks legs (calls={len(calls)}, puts={len(puts)})",
        )

    # Tie-break deterministically by higher strike for CE (further OTM) and lower strike for PE
    short_ce = min(
        calls,
        key=lambda b: (abs((b.delta or 0.0) - legs_cfg.short_ce_delta), -b.strike),
    )
    short_pe = min(
        puts,
        key=lambda b: (abs((b.delta or 0.0) - legs_cfg.short_pe_delta), b.strike),
    )

    ce_err = abs((short_ce.delta or 0.0) - legs_cfg.short_ce_delta)
    pe_err = abs((short_pe.delta or 0.0) - legs_cfg.short_pe_delta)
    if ce_err > legs_cfg.min_delta_tolerance or pe_err > legs_cfg.min_delta_tolerance:
        return (
            None,
            SkipReason.DELTA_TOLERANCE_EXCEEDED,
            f"Delta error exceeded tolerance (ce_err={ce_err:.4f}, pe_err={pe_err:.4f}, tol={legs_cfg.min_delta_tolerance})",
        )

    if short_pe.strike >= short_ce.strike:
        return (
            None,
            SkipReason.WING_ORDER_INVALID,
            f"Short PE strike ({short_pe.strike}) >= Short CE strike ({short_ce.strike})",
        )

    target_long_ce = short_ce.strike + legs_cfg.long_ce_wing_points
    target_long_pe = short_pe.strike - legs_cfg.long_pe_wing_points

    by_key = {(b.option_type, round(b.strike, 2)): b for b in enriched}
    long_ce = by_key.get((OptionType.CE, round(target_long_ce, 2)))
    long_pe = by_key.get((OptionType.PE, round(target_long_pe, 2)))

    if long_ce is None or long_pe is None:
        missing = []
        if long_ce is None:
            missing.append(f"CE {target_long_ce}")
        if long_pe is None:
            missing.append(f"PE {target_long_pe}")
        return (
            None,
            SkipReason.MISSING_LONG_WING,
            f"Missing exact protective wing strike(s): {', '.join(missing)}",
        )

    if legs_cfg.require_positive_volume and (long_ce.volume <= 0 or long_pe.volume <= 0):
        return (
            None,
            SkipReason.STALE_OR_ILLIQUID_BAR,
            "Protective wing has zero volume on entry bar",
        )

    return (
        SelectedIronCondorLegs(
            short_ce=short_ce,
            long_ce=long_ce,
            short_pe=short_pe,
            long_pe=long_pe,
            forward_price=forward,
        ),
        None,
        "",
    )
