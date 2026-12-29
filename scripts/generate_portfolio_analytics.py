"""Generate clean post-fix portfolio analytics bundles (synchronized_close, vol > 0).

Writes bundles for:
- strict_v1_0p5pct (exact v1 ₹7,500 budget)
- research_variant_2p5pct (with slippage ON)
- research_variant_2p5pct_no_slip (with slippage OFF)
Also writes full leg-level audit CSVs and clean summary JSONs used by the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nifty_research.analytics.portfolio_analytics import compute_and_export_portfolio_analytics
from nifty_research.backtest.event_engine import EventDrivenICBacktester
from nifty_research.core.config import (
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)


def main() -> int:
    # Raw traded Bhavcopy OHLC only — NO stale settlement_price fallback!
    df = pd.read_parquet("data/processed/bhavcopy/nifty_options_eod.parquet").copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date

    specs = load_market_specs_config("config/market_specs.yaml")
    costs = load_execution_costs_config("config/execution_costs.yaml")

    runs = [
        ("strict_v1_0p5pct", "config/strategy_ic_45dte_eod.yaml", True),
        ("research_variant_2p5pct", "config/research_variant_ic_45dte_eod_2p5pct.yaml", True),
        ("research_variant_2p5pct_no_slip", "config/research_variant_ic_45dte_eod_2p5pct.yaml", False),
    ]

    for label, cfg_path, apply_slip in runs:
        strat = load_strategy_config(cfg_path)
        eng = EventDrivenICBacktester(
            strategy_cfg=strat,
            costs_cfg=costs,
            market_specs_cfg=specs,
            trigger_basis="synchronized_close",
            require_positive_volume_for_fill=True,
            apply_slippage=apply_slip,
        )
        res = eng.run(df)

        audit_by_exp = {a.expiry_date: a for a in res.entry_audits}
        trade_rows = []
        leg_rows = []
        for t in res.trades:
            aud = audit_by_exp.get(t.expiry_date.isoformat())
            ce_leg = next((l for l in t.legs if l.leg_name == "short_ce"), None)
            lce_leg = next((l for l in t.legs if l.leg_name == "long_ce"), None)
            pe_leg = next((l for l in t.legs if l.leg_name == "short_pe"), None)
            lpe_leg = next((l for l in t.legs if l.leg_name == "long_pe"), None)
            trade_rows.append(
                {
                    "position_id": t.position_id,
                    "expiry_date": t.expiry_date.isoformat(),
                    "entry_timestamp": t.entry_timestamp.isoformat(),
                    "exit_timestamp": t.exit_timestamp.isoformat(),
                    "entry_date": t.entry_date.isoformat(),
                    "exit_date": t.exit_date.isoformat(),
                    "holding_calendar_days": t.holding_calendar_days,
                    "lots": t.lots,
                    "lot_size": t.lot_size,
                    "quantity": t.lots * t.lot_size,
                    "entry_spot": round(t.entry_spot, 2),
                    "exit_spot": round(t.exit_spot, 2),
                    "short_pe_strike": pe_leg.strike if pe_leg else None,
                    "long_pe_strike": lpe_leg.strike if lpe_leg else None,
                    "short_ce_strike": ce_leg.strike if ce_leg else None,
                    "long_ce_strike": lce_leg.strike if lce_leg else None,
                    "strikes": f"{int(lpe_leg.strike)}/{int(pe_leg.strike)}/{int(ce_leg.strike)}/{int(lce_leg.strike)}" if (ce_leg and lce_leg and pe_leg and lpe_leg) else "",
                    "wing_width_points": (lce_leg.strike - ce_leg.strike) if (ce_leg and lce_leg) else None,
                    "short_ce_delta": aud.short_ce_delta if aud else None,
                    "short_pe_delta": aud.short_pe_delta if aud else None,
                    "short_ce_iv": aud.short_ce_iv if aud else None,
                    "entry_credit_pts": t.entry_credit_fill_points,
                    "exit_cost_pts": t.exit_cost_fill_points,
                    "planned_expiry_risk_inr": t.planned_expiry_risk_inr,
                    "gross_pnl_inr": t.gross_pnl_inr,
                    "total_costs_inr": t.total_costs_inr,
                    "total_slippage_inr": t.total_slippage_inr,
                    "net_pnl_inr": t.net_pnl_inr,
                    "exit_reason": t.exit_reason.value,
                    "mfe_inr": t.mfe_inr,
                    "mae_inr": t.mae_inr,
                }
            )
            for lg in t.legs:
                leg_rows.append(
                    {
                        "position_id": t.position_id,
                        "expiry_date": t.expiry_date.isoformat(),
                        "exit_reason": t.exit_reason.value,
                        **lg.model_dump(mode="json"),
                    }
                )

        skip_rows = [s.model_dump(mode="json") for s in res.skips]
        eq_rows = [e.model_dump(mode="json") for e in res.equity_curve]

        out_dir = Path("data_store/reports/portfolio_analytics") / label
        summary = compute_and_export_portfolio_analytics(
            initial_capital_inr=strat.portfolio.initial_capital,
            trades_df=pd.DataFrame(trade_rows),
            skips_df=pd.DataFrame(skip_rows),
            equity_df=pd.DataFrame(eq_rows),
            output_dir=out_dir,
            has_reliable_margin=False,
        )
        pd.DataFrame(trade_rows).to_csv(out_dir / "trades_detailed.csv", index=False)
        pd.DataFrame(leg_rows).to_csv(out_dir / "legs_detailed.csv", index=False)
        pd.DataFrame(skip_rows).to_csv(out_dir / "skips_detailed.csv", index=False)
        print(
            f"{label}: trades={summary['total_trades']} skips={summary['total_skips_and_rejections']} "
            f"gross=₹{summary['gross_pnl_inr']:,.2f} slip=₹{summary['total_slippage_inr']:,.2f} "
            f"costs=₹{summary['total_charges_inr']:,.2f} net=₹{summary['net_pnl_inr']:,.2f} "
            f"win_rate={summary['win_rate_pct']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
