"""Reproducible CLI for systematic IS/OOS parameter research & sensitivity reporting.

NEVER optimizes on full data and reports the same data as proof.
NEVER automatically selects a winning live strategy or enables live trading.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from nifty_research.core.config import (
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.research.framework import (
    ExperimentRegistry,
    SystematicResearchRunner,
    compute_causal_atm_iv_percentiles,
    compute_data_version,
    compute_sensitivity_table,
    expand_parameter_grid,
    slice_chronological,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run systematic IS/OOS parameter research")
    parser.add_argument("--opt-config", default="config/optimization_ic.yaml")
    parser.add_argument("--strategy-config", default="config/research_variant_ic_45dte_eod_2p5pct.yaml")
    parser.add_argument("--data", default="data/processed/bhavcopy/nifty_options_eod.parquet")
    parser.add_argument("--sweep-id", default=None)
    parser.add_argument("--max-trials", type=int, default=None, help="Run first N grid combos (pilot mode)")
    args = parser.parse_args()

    opt_raw = yaml.safe_load(Path(args.opt_config).read_text(encoding="utf-8"))
    base_cfg = load_strategy_config(args.strategy_config)
    costs_cfg = load_execution_costs_config("config/execution_costs.yaml")
    specs_cfg = load_market_specs_config("config/market_specs.yaml")

    df = pd.read_parquet(args.data)
    data_ver = compute_data_version(df, source_label=args.data)
    iv_pcts = compute_causal_atm_iv_percentiles(
        df,
        risk_free_rate=base_cfg.pricing.risk_free_rate,
        dividend_yield=base_cfg.pricing.dividend_yield,
        lookback_trading_days=int(opt_raw["iv_filter"]["lookback_trading_days"]),
    )

    cs = opt_raw["chronological_split"]
    is_df = slice_chronological(df, date.fromisoformat(cs["in_sample_start"]), date.fromisoformat(cs["in_sample_end"]))
    oos_df = slice_chronological(df, date.fromisoformat(cs["out_of_sample_start"]), date.fromisoformat(cs["out_of_sample_end"]))

    grid = opt_raw["parameter_grid"]
    combos = expand_parameter_grid(grid)
    if args.max_trials is not None:
        combos = combos[: args.max_trials]

    sweep_id = args.sweep_id or f"research_{uuid.uuid4().hex[:8]}"
    out_dir = Path("data_store/reports/research") / sweep_id
    out_dir.mkdir(parents=True, exist_ok=True)
    max_workers = int(opt_raw["execution"]["max_workers"]) if opt_raw["execution"]["parallel_enabled"] else 1

    with ExperimentRegistry("data_store/metadata.duckdb") as reg:
        runner = SystematicResearchRunner(
            base_strategy_cfg=base_cfg,
            costs_cfg=costs_cfg,
            market_specs_cfg=specs_cfg,
            registry=reg,
            strategy_version=str(opt_raw.get("strategy_version", base_cfg.version)),
            max_workers=max_workers,
            ranking_cfg=opt_raw.get("ranking", {}),
        )
        is_stats = runner.run_sweep(
            df=is_df, param_combos=combos, sweep_id=sweep_id,
            split_label="in_sample", data_version=data_ver, iv_pct_by_date=iv_pcts,
        )
        oos_stats = runner.run_sweep(
            df=oos_df, param_combos=combos, sweep_id=sweep_id,
            split_label="out_of_sample", data_version=data_ver, iv_pct_by_date=iv_pcts,
        )
        all_df = reg.load_sweep(sweep_id)

    is_res = all_df.loc[all_df["split_label"] == "in_sample"].copy()
    oos_res = all_df.loc[all_df["split_label"] == "out_of_sample"].copy()
    is_res.to_csv(out_dir / "in_sample_results.csv", index=False)
    oos_res.to_csv(out_dir / "out_of_sample_results.csv", index=False)

    sens_is = compute_sensitivity_table(is_res, list(grid.keys()))
    sens_oos = compute_sensitivity_table(oos_res, list(grid.keys()))
    sens_is.to_csv(out_dir / "sensitivity_in_sample.csv", index=False)
    sens_oos.to_csv(out_dir / "sensitivity_out_of_sample.csv", index=False)

    summary = {
        "sweep_id": sweep_id,
        "data_version": data_ver,
        "strategy_version": str(opt_raw.get("strategy_version", base_cfg.version)),
        "in_sample_window": f"{cs['in_sample_start']} -> {cs['in_sample_end']}",
        "out_of_sample_window": f"{cs['out_of_sample_start']} -> {cs['out_of_sample_end']}",
        "in_sample_stats": is_stats,
        "out_of_sample_stats": oos_stats,
        "note": "No winner automatically selected. Review IS vs OOS stability and flags manually.",
    }
    (out_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved reports under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
