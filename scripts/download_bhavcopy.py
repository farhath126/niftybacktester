"""Resumable CLI for downloading and normalizing free NSE UDiFF F&O Bhavcopy archives."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config
from nifty_research.data.bhavcopy import BhavcopyIngestor


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download & normalize NSE UDiFF F&O Bhavcopy (free)")
    parser.add_argument("--start", default="2024-07-01", help="Start date YYYY-MM-DD (UDiFF starts Jul 2024)")
    parser.add_argument("--end", default=date.today().isoformat(), help="End date YYYY-MM-DD")
    parser.add_argument("--raw-dir", default="data/raw/bhavcopy")
    parser.add_argument("--processed-dir", default="data/processed/bhavcopy")
    parser.add_argument("--pace", type=float, default=0.15, help="Seconds between HTTP requests")
    parser.add_argument("--all-expiries", action="store_true", help="Keep weekly + monthly expiries")
    parser.add_argument("--skip-download", action="store_true", help="Rebuild Parquet from local ZIPs only")
    args = parser.parse_args()

    calendar = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    ingestor = BhavcopyIngestor(
        calendar=calendar,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        pace_seconds=args.pace,
    )
    if not args.skip_download:
        dl_stats = ingestor.download_range(
            start_date=date.fromisoformat(args.start),
            end_date=date.fromisoformat(args.end),
        )
        print("Download summary:", json.dumps(dl_stats, indent=2))

    out_path, norm_summary = ingestor.build_normalized_parquet(monthly_only=not args.all_expiries)
    print(f"Normalized Parquet: {out_path}")
    print("Normalization summary:", json.dumps(norm_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
