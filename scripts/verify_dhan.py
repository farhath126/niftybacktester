"""Read-only probe to verify DhanHQ v2 rolling options API coverage before downloading.

Checks expiryCode (1/2/3) and strike offsets (ATM, ATM+10, ATM+15, ATM+20) empirically.
"""

from __future__ import annotations

import argparse
from datetime import date

from dotenv import load_dotenv

from nifty_research.core.config import load_base_config
from nifty_research.data.dhan_client import DhanAPIError, DhanRollingOptionsClient


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Verify DhanHQ rollingoption API coverage (read-only)")
    parser.add_argument("--date", required=True, help="Trading date YYYY-MM-DD")
    parser.add_argument("--interval", type=int, default=5, help="Candle interval minutes")
    args = parser.parse_args()

    target_date = date.fromisoformat(args.date)
    cfg = load_base_config("config/base.yaml")
    client = DhanRollingOptionsClient(cfg.dhan)

    strikes_to_test = ["ATM", "ATM+3", "ATM+10", "ATM+15", "ATM+20", "ATM-10"]
    for expiry_code in (1, 2, 3):
        print(f"\n=== expiryFlag=MONTH expiryCode={expiry_code} date={target_date} ===")
        for strike in strikes_to_test:
            try:
                env = client.fetch_rolling_options(
                    from_date=target_date,
                    to_date=target_date,
                    strike=strike,
                    option_type="CALL",
                    expiry_flag="MONTH",
                    expiry_code=expiry_code,
                    interval_minutes=args.interval,
                )
                data = env.get("response", {}).get("data", {})
                ce = data.get("ce", data) if isinstance(data, dict) else {}
                n_bars = len(ce.get("timestamp", [])) if isinstance(ce, dict) else 0
                keys = sorted(ce.keys()) if isinstance(ce, dict) else []
                sample_strike = ce["strike"][0] if isinstance(ce, dict) and ce.get("strike") else None
                sample_iv = ce["iv"][0] if isinstance(ce, dict) and ce.get("iv") else None
                print(f"  {strike:7s} -> OK bars={n_bars:3d} sample_strike={sample_strike} sample_iv={sample_iv} keys={keys}")
            except DhanAPIError as exc:
                print(f"  {strike:7s} -> API_ERROR: {exc}")


if __name__ == "__main__":
    main()
