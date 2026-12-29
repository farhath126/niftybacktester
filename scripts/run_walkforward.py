"""Run expanding or rolling walk-forward evaluation on reconstructed Parquet data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nifty_research.core.config import (
    load_base_config,
    load_execution_costs_config,
    load_market_specs_config,
    load_optimization_config,
    load_strategy_config,
)
from nifty_research.core.metadata_db import MetadataDB
from nifty_research.research.optimizer import run_walk_forward


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward testing CLI")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--opt-config", default="config/optimization_ic.yaml")
    parser.add_argument("--strategy", default="config/strategy_ic_45dte.yaml")
    args = parser.parse_args()

    base_cfg = load_base_config("config/base.yaml")
    strategy_cfg = load_strategy_config(args.strategy)
    costs_cfg = load_execution_costs_config("config/execution_costs.yaml")
    specs_cfg = load_market_specs_config("config/market_specs.yaml")
    opt_cfg = load_optimization_config(args.opt_config)

    data_dir = Path(args.data_dir or base_cfg.paths.reconstructed_dir)
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found under {data_dir}.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    with MetadataDB(
        base_cfg.paths.metadata_db,
        memory_limit=base_cfg.duckdb.memory_limit,
        threads=base_cfg.duckdb.threads,
    ) as db:
        wf_df = run_walk_forward(
            df,
            base_strategy_cfg=strategy_cfg,
            costs_cfg=costs_cfg,
            market_specs_cfg=specs_cfg,
            opt_cfg=opt_cfg,
            db=db,
        )
    print(wf_df.to_string(index=False))


if __name__ == "__main__":
    main()
