"""CLI entrypoint for robust 1-minute NIFTY expired rolling options downloading.

Examples:
    python -m data.download --start 2023-01-01 --end 2023-02-01
    python -m data.download --start 2023-01-01 --end 2023-02-01 --dry-run
    python -m data.download --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from dotenv import load_dotenv

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_base_config, load_market_specs_config
from nifty_research.data.dhan_archive import RawResponseArchive
from nifty_research.data.dhan_client import DhanAuthError, DhanRollingOptionsClient
from nifty_research.data.historical_downloader import HistoricalRollingDownloader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m data.download",
        description="Resumable 1-minute NIFTY monthly rolling options downloader (DhanHQ v2).",
    )
    parser.add_argument("--start", default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="Plan chunks & filenames without calling API")
    parser.add_argument("--resume", action="store_true", help="Resume incomplete/pending/failed jobs from manifest")
    parser.add_argument("--expiry-flag", default="MONTH", choices=["MONTH", "WEEK"])
    parser.add_argument("--expiry-code", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--interval", type=int, default=1, choices=[1, 5, 15, 25, 60])
    parser.add_argument("--max-offset", type=int, default=10, help="ATM±N offset range (0..10)")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=1,
        help="Max inclusive calendar days per request (live API verified max is 2; recommended 1)",
    )
    parser.add_argument("--raw-dir", default="data/raw/dhan", help="Raw JSON archive directory")
    parser.add_argument("--processed-dir", default="data/processed", help="Normalized Parquet output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()
    args = build_parser().parse_args(argv)

    start_dt = date.fromisoformat(args.start) if args.start else None
    end_dt = date.fromisoformat(args.end) if args.end else None

    base_cfg = load_base_config("config/base.yaml")
    specs_cfg = load_market_specs_config("config/market_specs.yaml")
    calendar = MarketCalendar(specs_cfg)

    client = None
    if not args.dry_run:
        try:
            archive = RawResponseArchive(args.raw_dir)
            client = DhanRollingOptionsClient(base_cfg.dhan, archive=archive)
        except DhanAuthError as exc:
            print(f"AUTH_ERROR: {exc}", file=sys.stderr)
            return 1

    downloader = HistoricalRollingDownloader(
        client=client,
        calendar=calendar,
        raw_root=args.raw_dir,
        processed_root=args.processed_dir,
        security_id=base_cfg.dhan.underlying_security_id,
        exchange_segment=base_cfg.dhan.underlying_segment,
        instrument=base_cfg.dhan.underlying_instrument,
        compression=base_cfg.parquet.compression,
    )

    try:
        report = downloader.run(
            start_date=start_dt,
            end_date=end_dt,
            resume=args.resume,
            dry_run=args.dry_run,
            expiry_flag=args.expiry_flag,
            expiry_code=args.expiry_code,
            interval_minutes=args.interval,
            max_offset=args.max_offset,
            chunk_days=args.chunk_days,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
