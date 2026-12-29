"""Validate DhanHQ v2 authentication & Data API subscription via GET /v2/profile.

Reads credentials from local .env / environment variables only.
All tokens and full client IDs are redacted from output and logs.
"""

from __future__ import annotations

import json
import logging
import sys

from dotenv import load_dotenv

from nifty_research.core.config import load_base_config
from nifty_research.data.dhan_client import (
    DhanAuthError,
    DhanIntegrationError,
    DhanRollingOptionsClient,
)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()
    cfg = load_base_config("config/base.yaml")

    try:
        client = DhanRollingOptionsClient(cfg.dhan)
        profile = client.validate_auth()
    except DhanAuthError as exc:
        print(f"AUTH_FAILED: {exc}", file=sys.stderr)
        return 1
    except DhanIntegrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("AUTH_OK (secrets redacted):")
    print(json.dumps(profile.redacted_summary(), indent=2))
    if str(profile.dataPlan or "").lower() != "active":
        print(
            "WARNING: dataPlan does not report 'Active'. "
            "Expired rolling options API requires an active Dhan Data API subscription.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
