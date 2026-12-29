"""Incremental, resumable DhanHQ rolling options downloader + normalizer + reconstructor."""

from __future__ import annotations

import argparse
import logging
from datetime import date

from dotenv import load_dotenv

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_base_config, load_market_specs_config
from nifty_research.core.metadata_db import MetadataDB
from nifty_research.data.dhan_archive import RawResponseArchive
from nifty_research.data.dhan_client import DhanRollingOptionsClient
from nifty_research.data.downloader import IncrementalDownloader
from nifty_research.data.normalizer import normalize_raw_directory
from nifty_research.data.reconstructor import rebuild_reconstructed_store


def _build_strike_list(max_offset: int) -> list[str]:
    strikes = ["ATM"]
    for i in range(1, max_offset + 1):
        strikes.append(f"ATM+{i}")
        strikes.append(f"ATM-{i}")
    return strikes


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()
    parser = argparse.ArgumentParser(description="Incremental DhanHQ rolling options downloader")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--expiry-code", type=int, default=1, help="0..3 (verify semantics live; 1=near,2=next,3=far)")
    parser.add_argument("--max-offset", type=int, default=10, help="Max ATM±N strike offset")
    parser.add_argument("--interval", type=int, default=1, help="Interval minutes (1,5,15,25,60)")
    parser.add_argument("--chunk-days", type=int, default=30, help="Calendar days per request (max 30)")
    parser.add_argument("--normalize", action="store_true", help="Normalize & reconstruct after download")
    args = parser.parse_args()

    base_cfg = load_base_config("config/base.yaml")
    specs_cfg = load_market_specs_config("config/market_specs.yaml")
    calendar = MarketCalendar(specs_cfg)

    rel_strikes = _build_strike_list(args.max_offset)
    archive = RawResponseArchive(base_cfg.paths.raw_dir)
    client = DhanRollingOptionsClient(base_cfg.dhan, archive=archive)

    with MetadataDB(
        base_cfg.paths.metadata_db,
        memory_limit=base_cfg.duckdb.memory_limit,
        threads=base_cfg.duckdb.threads,
    ) as db:
        dl = IncrementalDownloader(client=client, db=db, raw_dir=base_cfg.paths.raw_dir)
        stats = dl.download_chunked_range(
            from_date=date.fromisoformat(args.start),
            to_date=date.fromisoformat(args.end),
            relative_strikes=rel_strikes,
            expiry_flag="MONTH",
            expiry_code=args.expiry_code,
            interval_minutes=args.interval,
            chunk_days=min(args.chunk_days, base_cfg.dhan.max_days_per_request),
        )
        print("Download summary:", stats)

        if args.normalize:
            norm_stats = normalize_raw_directory(
                raw_dir=base_cfg.paths.raw_dir,
                output_dir=base_cfg.paths.normalized_options_dir,
                calendar=calendar,
                compression=base_cfg.parquet.compression,
            )
            print("Normalization summary:", norm_stats)
            rec_stats = rebuild_reconstructed_store(
                normalized_dir=base_cfg.paths.normalized_options_dir,
                reconstructed_dir=base_cfg.paths.reconstructed_dir,
                calendar=calendar,
                compression=base_cfg.parquet.compression,
            )
            print("Reconstruction summary:", rec_stats)


if __name__ == "__main__":
    main()
