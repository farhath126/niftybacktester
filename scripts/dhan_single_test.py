"""Single-request test command for POST /v2/charts/rollingoption (<=30 calendar days).

Saves the raw JSON response to disk *before* transforming/validating,
and prints the exact request payload and redacted response structure.
Never prints access tokens or unmasked client IDs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from dotenv import load_dotenv

from nifty_research.core.config import load_base_config
from nifty_research.data.dhan_archive import RawResponseArchive
from nifty_research.data.dhan_client import (
    DhanIntegrationError,
    DhanRollingOptionsClient,
)
from nifty_research.data.dhan_schemas import redact_response_structure


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Single-request test for DhanHQ expired rolling options API"
    )
    parser.add_argument("--from-date", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--to-date", required=True, help="End date YYYY-MM-DD (live API max: toDate - fromDate <= 1 day)")
    parser.add_argument("--strike", default="ATM", help="ATM or ATM+N / ATM-N")
    parser.add_argument("--option-type", default="CALL", choices=["CALL", "PUT"])
    parser.add_argument("--expiry-flag", default="MONTH", choices=["WEEK", "MONTH"])
    parser.add_argument("--expiry-code", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--interval", type=int, default=1, choices=[1, 5, 15, 25, 60])
    parser.add_argument("--security-id", default=None, help="Override securityId (default 13 for NIFTY)")
    args = parser.parse_args()

    cfg = load_base_config("config/base.yaml")
    archive = RawResponseArchive(cfg.paths.raw_dir)

    try:
        client = DhanRollingOptionsClient(cfg.dhan, archive=archive)
        result = client.fetch_rolling_options(
            from_date=date.fromisoformat(args.from_date),
            to_date=date.fromisoformat(args.to_date),
            strike=args.strike,
            option_type=args.option_type,
            expiry_flag=args.expiry_flag,
            expiry_code=args.expiry_code,
            interval_minutes=args.interval,
            security_id=args.security_id,
        )
    except (DhanIntegrationError, ValueError) as exc:
        print(f"REQUEST_FAILED: {exc}", file=sys.stderr)
        return 1

    output = {
        "endpoint": f"{cfg.dhan.base_url.rstrip('/')}{cfg.dhan.rolling_endpoint}",
        "headers_sent": {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "access-token": "[REDACTED]",
            "client-id": "[REDACTED]" if client.client_id else "[NOT_SET]",
        },
        "request_payload": result["request"],
        "http_status": result["http_status"],
        "duration_ms": result["duration_ms"],
        "row_count": result["row_count"],
        "missing_requested_fields": result["missing_requested_fields"],
        "archived_raw_path": result["raw_path"],
        "archived_sha256": result["sha256"],
        "response_structure": redact_response_structure(result["response"], max_sample_items=2),
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
