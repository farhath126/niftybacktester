"""Run IronCondorConstructor audit on every 45-DTE monthly entry in the Bhavcopy dataset."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config
from nifty_research.pricing.ic_constructor import ICConstructionConfig, IronCondorConstructor


def main() -> int:
    in_path = Path("data/processed/bhavcopy/nifty_options_eod.parquet")
    out_dir = Path("data/processed/ic_entry_audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(in_path)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date

    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    cfg = ICConstructionConfig(
        short_delta=0.20,
        delta_tolerance=0.05,
        wing_width_points=500.0,
        min_credit_points=0.0,
        min_option_premium=0.5,
        min_liquidity_volume=0.0,
    )
    constructor = IronCondorConstructor(cfg)

    expiries = sorted(e for e in df["expiry_date"].unique() if e <= date(2026, 12, 31))
    records = []
    for exp in expiries:
        entry_dt = cal.select_entry_date(exp, target_dte=45, fallback="nearest_trading_day")
        if entry_dt < df["trade_date"].min() or entry_dt > df["trade_date"].max():
            continue
        snap = df.loc[(df["expiry_date"] == exp) & (df["trade_date"] == entry_dt)]
        entry_ts = datetime.combine(entry_dt, time(15, 30))
        rec = constructor.construct(snap, entry_timestamp=entry_ts, expiry_date=exp)
        records.append(rec)

    (out_dir / "entry_audit_records.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in records], indent=2), encoding="utf-8"
    )
    flat = [
        {
            "trade_date": r.trade_date,
            "expiry_date": r.expiry_date,
            "dte": r.calendar_dte,
            "spot": r.spot,
            "forward": r.forward_price,
            "greek_source": r.greek_source,
            "eligible": r.eligible,
            "rejection_reason": r.rejection_reason,
            "short_ce": r.short_ce_strike,
            "long_ce": r.long_ce_strike,
            "short_pe": r.short_pe_strike,
            "long_pe": r.long_pe_strike,
            "short_ce_delta": r.short_ce_delta,
            "short_pe_delta": r.short_pe_delta,
            "net_credit_pts": r.net_credit_points,
            "max_loss_pts": r.max_expiry_loss_points,
            "bid_ask_check": r.bid_ask_check_status,
            "detail": r.rejection_detail,
        }
        for r in records
    ]
    pd.DataFrame(flat).to_csv(out_dir / "entry_audit_records.csv", index=False)

    n_ok = sum(1 for r in records if r.eligible)
    reasons = dict(Counter(r.rejection_reason for r in records if not r.eligible))
    print(f"Audited {len(records)} monthly 45-DTE entries | Eligible: {n_ok} | Rejected: {len(records) - n_ok}")
    print(f"Rejection reasons: {reasons}")
    print(f"Saved: {out_dir / 'entry_audit_records.csv'} and entry_audit_records.json")
    for row in flat:
        status = "OK" if row["eligible"] else f"REJECT({row['rejection_reason']})"
        print(
            f"  {row['trade_date']} -> {row['expiry_date']} (DTE {row['dte']}) | "
            f"spot={row['spot']} | {status} | credit={row['net_credit_pts']} | "
            f"strikes={row['long_pe']}/{row['short_pe']}/{row['short_ce']}/{row['long_ce']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
