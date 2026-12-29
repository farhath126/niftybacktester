"""CLI to reconstruct fixed-strike contract histories from raw DhanHQ rolling JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config
from nifty_research.data.fixed_contract_engine import (
    FixedContractReconstructor,
    ReconstructionConfig,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct fixed-strike NIFTY option histories from raw Dhan JSON files"
    )
    parser.add_argument(
        "--raw-dirs",
        nargs="+",
        default=["data/raw/dhan", "data_store/raw/dhan_rollingoption"],
        help="Raw JSON directories to scan",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/fixed_contracts",
        help="Output directory for fixed_contracts.parquet and reconstruction_report.md",
    )
    parser.add_argument("--interval", type=int, default=1)
    args = parser.parse_args()

    raw_files: list[Path] = []
    manifest_paths: list[Path] = []
    for d in args.raw_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for fp in sorted(p.rglob("*.json")):
            if fp.name == "download_manifest.json":
                manifest_paths.append(fp)
            else:
                raw_files.append(fp)

    calendar = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    engine = FixedContractReconstructor(
        calendar=calendar,
        config=ReconstructionConfig(interval_minutes=args.interval),
    )
    contracts_df, gaps_df, transitions_df, report = engine.reconstruct_from_files(
        raw_files=raw_files,
        manifest_paths=manifest_paths,
    )
    out_dir = engine.write_outputs(
        contracts_df, gaps_df, transitions_df, report, output_dir=args.output_dir
    )
    print(f"Reconstruction outputs written to: {out_dir}")
    print((out_dir / "reconstruction_report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
