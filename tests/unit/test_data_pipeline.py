from datetime import date
from pathlib import Path

import pandas as pd

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config
from nifty_research.core.metadata_db import MetadataDB
from nifty_research.data.downloader import IncrementalDownloader
from nifty_research.data.normalizer import normalize_raw_payload
from nifty_research.data.reconstructor import reconstruct_fixed_contracts


class _FakeDhanClient:
    def __init__(self, fail_once_date: date | None = None) -> None:
        self.calls = 0
        self.fail_once_date = fail_once_date
        self._failed = False

    def fetch_rolling_options(
        self,
        *,
        from_date: date,
        to_date: date,
        strike: str,
        option_type: str,
        expiry_flag: str = "MONTH",
        expiry_code: int = 2,
        interval_minutes: int | None = None,
    ) -> dict:
        self.calls += 1
        if self.fail_once_date == from_date and not self._failed:
            self._failed = True
            raise RuntimeError("transient network error")
        return {
            "request": {
                "drvOptionType": option_type,
                "expiryFlag": expiry_flag,
                "expiryCode": expiry_code,
                "strike": strike,
                "fromDate": from_date.isoformat(),
                "toDate": to_date.isoformat(),
            },
            "response": {
                "data": {
                    "ce" if option_type == "CALL" else "pe": {
                        "timestamp": [f"{from_date.isoformat()}T10:00:00+05:30"],
                        "open": [100.0],
                        "high": [105.0],
                        "low": [95.0],
                        "close": [102.0],
                        "volume": [1000],
                        "oi": [5000],
                        "iv": [14.2],
                        "strike": [24000.0],
                        "spot": [24010.0],
                    }
                }
            },
        }


def test_resumable_downloader_skips_completed_and_retries_failed(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.duckdb"
    raw_dir = tmp_path / "raw"
    client = _FakeDhanClient(fail_once_date=date(2025, 6, 10))
    with MetadataDB(db_path) as db:
        dl = IncrementalDownloader(client=client, db=db, raw_dir=raw_dir)
        s1 = dl.download_day_matrix(
            trading_days=[date(2025, 6, 10), date(2025, 6, 11)],
            relative_strikes=["ATM"],
            option_types=["CALL"],
            expiry_code=2,
            interval_minutes=5,
        )
        assert s1 == {"completed": 1, "empty": 0, "skipped": 0, "failed": 1}

        # Second run skips completed day (6/11) and retries failed day (6/10)
        s2 = dl.download_day_matrix(
            trading_days=[date(2025, 6, 10), date(2025, 6, 11)],
            relative_strikes=["ATM"],
            option_types=["CALL"],
            expiry_code=2,
            interval_minutes=5,
        )
        assert s2 == {"completed": 1, "empty": 0, "skipped": 1, "failed": 0}
        assert client.calls == 3


def test_normalize_and_reconstruct_resolves_collisions() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    client = _FakeDhanClient()
    env1 = client.fetch_rolling_options(
        from_date=date(2025, 6, 10), to_date=date(2025, 6, 10), strike="ATM", option_type="CALL"
    )
    env2 = client.fetch_rolling_options(
        from_date=date(2025, 6, 10), to_date=date(2025, 6, 10), strike="ATM+1", option_type="CALL"
    )
    env2["response"]["data"]["ce"]["volume"] = [2500]  # higher volume wins collision

    df = pd.concat(
        [normalize_raw_payload(env1, cal), normalize_raw_payload(env2, cal)],
        ignore_index=True,
    )
    assert df["vendor_iv"].iloc[0] < 1.0  # Normalized 14.2 -> 0.142
    rec, stats = reconstruct_fixed_contracts(df, cal)
    assert stats["collisions_resolved"] == 1
    assert len(rec) == 1
    assert rec["volume"].iloc[0] == 2500
    assert rec["source_relative_strike"].iloc[0] == "ATM+1"
