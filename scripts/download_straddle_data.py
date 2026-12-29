from __future__ import annotations

import argparse
import json
from datetime import date

from dotenv import load_dotenv

from nifty_research.core.config import load_base_config
from nifty_research.data.straddle_downloader import (
    StraddleDownloadRequest,
    rebuild_all_parquets,
    run_straddle_download,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable DhanHQ 1-minute NIFTY straddle data downloader")
    parser.add_argument("--start", default="2020-08-01", help="Start date YYYY-MM-DD (Dhan starts ~2020-08-03)")
    parser.add_argument("--end", default=date.today().isoformat(), help="End date YYYY-MM-DD")
    parser.add_argument("--expiry-flag", choices=["WEEK", "MONTH"], default="WEEK")
    parser.add_argument("--expiry-code", type=int, default=1)
    parser.add_argument("--max-offset", type=int, default=4, help="ATM±offset (0..10)")
    parser.add_argument("--order", choices=["newest", "oldest"], default="newest")
    parser.add_argument("--rps", type=float, default=3.0, help="Requests per second (0.5..6.0)")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rebuild-parquet", action="store_true")
    args = parser.parse_args()

    load_dotenv(".env")
    if args.rebuild_parquet:
        stats = rebuild_all_parquets(expiry_flag=args.expiry_flag, expiry_code=args.expiry_code)
        print(json.dumps(stats, indent=2))
        return 0

    base_cfg = load_base_config("config/base.yaml")
    req = StraddleDownloadRequest(
        start_date=date.fromisoformat(args.start),
        end_date=date.fromisoformat(args.end),
        expiry_flag=args.expiry_flag,
        expiry_code=args.expiry_code,
        max_offset=args.max_offset,
        order=args.order,
        requests_per_second=args.rps,
        retry_failed=args.retry_failed,
    )
    snap = run_straddle_download(req, base_cfg, dry_run=args.dry_run)
    print(json.dumps(snap, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
