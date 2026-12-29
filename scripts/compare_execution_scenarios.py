"""Compare Optimistic, Base, and Stress execution models on real 2024–2026 NSE Bhavcopy EOD data.

IMPORTANT DISCLAIMER:
- Uses a SEPARATE research sizing config (2.5% expiry risk = ₹37,500) strictly so 1-lot
  historical trades execute across lot-size regimes (25 / 75 / 65). Strict v1 (0.5% = ₹7,500)
  remains untouched in config/strategy_ic_45dte.yaml.
- All results are OHLC/EOD approximations — NOT executable bid/ask backtests.
- No profitability claims are made.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nifty_research.backtest.event_engine import EventDrivenICBacktester
from nifty_research.core.config import (
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.enums import SlippageMode
from nifty_research.execution.scenarios import (
    HardenedExecutionModel,
    load_execution_scenarios,
    price_trade_under_scenario,
)


def main() -> int:
    df = pd.read_parquet("data/processed/bhavcopy/nifty_options_eod.parquet")
    # For zero-volume EOD rows where OpnPric==0, expose settlement_price only via separate explicit research copy
    # and document it transparently in output metadata.
    df = df.copy()
    zero_open = df["open"].isna() | (df["open"] <= 0)
    zero_close = df["close"].isna() | (df["close"] <= 0)
    df.loc[zero_open, "open"] = df.loc[zero_open, "settlement_price"]
    df.loc[zero_close, "close"] = df.loc[zero_close, "settlement_price"]
    df.loc[df["high"] <= 0, "high"] = df.loc[df["high"] <= 0, "settlement_price"]
    df.loc[df["low"] <= 0, "low"] = df.loc[df["low"] <= 0, "settlement_price"]

    specs = load_market_specs_config("config/market_specs.yaml")
    costs_cfg = load_execution_costs_config("config/execution_costs.yaml")
    zero_slip_costs = costs_cfg.model_copy(deep=True)
    zero_slip_costs.slippage.mode = SlippageMode.ZERO

    strat = load_strategy_config("config/research_variant_ic_45dte_eod_2p5pct.yaml")
    engine = EventDrivenICBacktester(strategy_cfg=strat, costs_cfg=zero_slip_costs, market_specs_cfg=specs)
    res = engine.run(df)

    # Index volume lookup by (trade_date, expiry_date, strike, option_type) for market impact proxy
    vol_idx = {
        (r.trade_date, r.expiry_date, float(r.strike), str(r.option_type)): float(r.volume)
        for r in df[["trade_date", "expiry_date", "strike", "option_type", "volume"]].itertuples(index=False)
    }

    scenarios = load_execution_scenarios("config/execution_scenarios.yaml")
    out_dir = Path("data_store/reports/execution_scenario_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detailed_trades = []
    for name in ("optimistic", "base", "stress"):
        model = HardenedExecutionModel(costs_cfg=costs_cfg, scenario=scenarios[name], scenario_name=name)
        sc_trades = []
        for tr in res.trades:
            legs_in = []
            for lg in tr.legs:
                legs_in.append(
                    {
                        "leg_name": lg.leg_name,
                        "opening_side": lg.opening_side,
                        "option_type": lg.option_type,
                        "strike": lg.strike,
                        "entry_reference_price": lg.entry_reference_price,
                        "exit_reference_price": lg.exit_reference_price,
                        "entry_volume": vol_idx.get((tr.entry_date, tr.expiry_date, float(lg.strike), lg.option_type)),
                        "exit_volume": vol_idx.get((tr.exit_date, tr.expiry_date, float(lg.strike), lg.option_type)),
                    }
                )
            priced = price_trade_under_scenario(
                trade_legs=legs_in,
                entry_date=tr.entry_date,
                exit_date=tr.exit_date,
                lot_size=tr.lot_size,
                lots=tr.lots,
                exit_reason=tr.exit_reason.value,
                model=model,
                exit_spot=tr.exit_spot,
            )
            priced["position_id"] = tr.position_id
            priced["entry_date"] = tr.entry_date.isoformat()
            priced["exit_date"] = tr.exit_date.isoformat()
            priced["expiry_date"] = tr.expiry_date.isoformat()
            priced["lot_size"] = tr.lot_size
            priced["exit_reason"] = tr.exit_reason.value
            priced["same_bar_tp_sl_conflict"] = tr.same_bar_tp_sl_conflict
            sc_trades.append(priced)
            detailed_trades.append(priced)

        tdf = pd.DataFrame(sc_trades)
        n = len(tdf)
        summary_rows.append(
            {
                "scenario": name,
                "label": scenarios[name].label,
                "trades": n,
                "gross_pnl_ref_inr": round(float(tdf["gross_pnl_ref_inr"].sum()), 2) if n else 0.0,
                "spread_slip_impact_inr": round(float(tdf["spread_slip_impact_inr"].sum()), 2) if n else 0.0,
                "brokerage_inr": round(float(tdf["brokerage_inr"].sum()), 2) if n else 0.0,
                "stt_inr": round(float(tdf["stt_inr"].sum()), 2) if n else 0.0,
                "exchange_txn_inr": round(float(tdf["exchange_txn_inr"].sum()), 2) if n else 0.0,
                "stamp_duty_inr": round(float(tdf["stamp_duty_inr"].sum()), 2) if n else 0.0,
                "sebi_and_ipft_inr": round(float((tdf["sebi_turnover_inr"] + tdf["ipft_inr"]).sum()), 2) if n else 0.0,
                "gst_inr": round(float(tdf["gst_inr"].sum()), 2) if n else 0.0,
                "total_costs_inr": round(float(tdf["total_statutory_and_brokerage_inr"].sum()), 2) if n else 0.0,
                "total_friction_inr": round(float(tdf["total_friction_inr"].sum()), 2) if n else 0.0,
                "net_pnl_inr": round(float(tdf["net_pnl_inr"].sum()), 2) if n else 0.0,
                "avg_friction_per_trade_inr": round(float(tdf["total_friction_inr"].mean()), 2) if n else 0.0,
            }
        )

    pd.DataFrame(summary_rows).to_csv(out_dir / "scenario_comparison.csv", index=False)
    (out_dir / "trade_cost_breakdowns.json").write_text(json.dumps(detailed_trades, indent=2), encoding="utf-8")

    lines = [
        "# Execution Scenario Comparison (Real 2024–2026 NSE Bhavcopy EOD)",
        "",
        "> **OHLC-Only Disclaimer:** Uses daily EOD Bhavcopy OHLC (with `settlement_price` fallback on zero-volume days where `open=0`). "
        "These are **OHLC-based approximations**, NOT executable bid/ask backtests. No profitability claims are made.",
        "> **Sizing Note:** Uses separate research variant (`config/research_variant_ic_45dte_eod_2p5pct.yaml`, `2.5%` expiry risk = `₹37,500`) "
        "so real 1-lot trades execute across historical lot sizes (`25 → 75 → 65`). Strict v1 (`0.5%` = `₹7,500`) remains unchanged.",
        "",
        f"- **Executed trades:** {len(res.trades)} | **Skipped signals:** {len(res.skips)}",
        f"- **Same-candle TP/SL adverse conflicts:** {sum(1 for t in res.trades if t.same_bar_tp_sl_conflict)}",
        "",
        "| Scenario | Gross Ref PnL (₹) | Slip/Spread/Impact (₹) | Brokerage (₹) | STT (₹) | Exch+SEBI+IPFT (₹) | Stamp (₹) | GST (₹) | Total Costs (₹) | Net PnL (₹) | Avg Friction/Trade (₹) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['scenario']}` | {r['gross_pnl_ref_inr']:,.2f} | {r['spread_slip_impact_inr']:,.2f} | "
            f"{r['brokerage_inr']:,.2f} | {r['stt_inr']:,.2f} | {r['exchange_txn_inr'] + r['sebi_and_ipft_inr']:,.2f} | "
            f"{r['stamp_duty_inr']:,.2f} | {r['gst_inr']:,.2f} | {r['total_costs_inr']:,.2f} | "
            f"**{r['net_pnl_inr']:,.2f}** | {r['avg_friction_per_trade_inr']:,.2f} |"
        )
    (out_dir / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
