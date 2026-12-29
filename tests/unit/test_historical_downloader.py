from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import DhanConfig, load_market_specs_config
from nifty_research.data.dhan_archive import RawResponseArchive
from nifty_research.data.dhan_client import DhanRollingOptionsClient, split_date_range_chunks
from nifty_research.data.historical_downloader import (
    HistoricalRollingDownloader,
    build_default_strikes,
    detect_series_node,
    normalize_chunk_response,
    parse_timestamp_with_epoch,
)


def _cal() -> MarketCalendar:
    return MarketCalendar(load_market_specs_config("config/market_specs.yaml"))


def _make_ce_payload(
    *,
    timestamps: list[Any],
    close: list[float] | None = None,
    include_iv: bool = True,
    leg_key: str = "ce",
    extra_leg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(timestamps)
    c_vals = close if close is not None else [100.0] * n
    node: dict[str, Any] = {
        "timestamp": timestamps,
        "open": list(c_vals),
        "high": [x + 2.0 for x in c_vals],
        "low": [max(0.0, x - 2.0) for x in c_vals],
        "close": list(c_vals),
        "volume": [1000.0] * n,
        "oi": [50000.0] * n,
        "strike": [18000.0] * n,
        "spot": [18010.0] * n,
    }
    if include_iv:
        node["iv"] = [14.5] * n
    data: dict[str, Any] = {leg_key: node}
    if extra_leg is not None:
        other = "pe" if leg_key == "ce" else "ce"
        data[other] = extra_leg
    return {"data": data}


def test_chunk_boundaries_and_strike_offsets() -> None:
    # Exactly 1 day
    assert split_date_range_chunks(date(2023, 1, 1), date(2023, 1, 1), max_days=30) == [
        (date(2023, 1, 1), date(2023, 1, 1))
    ]
    # Exactly 30 inclusive days -> 1 chunk
    assert split_date_range_chunks(date(2023, 1, 1), date(2023, 1, 30), max_days=30) == [
        (date(2023, 1, 1), date(2023, 1, 30))
    ]
    # 32 inclusive days (2023-01-01 to 2023-02-01) -> 2 chunks (30 + 2)
    chunks = split_date_range_chunks(date(2023, 1, 1), date(2023, 2, 1), max_days=30)
    assert chunks == [
        (date(2023, 1, 1), date(2023, 1, 30)),
        (date(2023, 1, 31), date(2023, 2, 1)),
    ]
    # Leap year boundary
    leap = split_date_range_chunks(date(2024, 2, 1), date(2024, 3, 2), max_days=30)
    assert leap == [(date(2024, 2, 1), date(2024, 3, 1)), (date(2024, 3, 2), date(2024, 3, 2))]
    # Reversed range rejected
    with pytest.raises(ValueError):
        split_date_range_chunks(date(2023, 2, 1), date(2023, 1, 1))

    strikes = build_default_strikes(10)
    assert len(strikes) == 21
    assert "ATM" in strikes and "ATM+10" in strikes and "ATM-10" in strikes


def test_epoch_preserved_and_converted_to_ist() -> None:
    # 2023-01-02 09:15:00 IST == 2023-01-02 03:45:00 UTC
    epoch_sec = 1672631100
    orig, ist_iso, dt_ist = parse_timestamp_with_epoch(epoch_sec)
    assert orig == epoch_sec
    assert ist_iso == "2023-01-02T09:15:00+05:30"
    assert dt_ist is not None and dt_ist.hour == 9 and dt_ist.minute == 15


def test_invalid_responses_flagged_not_discarded_or_forward_filled() -> None:
    cal = _cal()
    req = {
        "drvOptionType": "CALL",
        "expiryFlag": "MONTH",
        "expiryCode": 1,
        "strike": "ATM",
        "interval": 1,
        "requiredData": ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"],
    }

    # 1) Wrong leg key (requested CALL, got 'pe') -> FAILED
    bad_leg = _make_ce_payload(timestamps=[1672631100], leg_key="pe")
    node, path, issues = detect_series_node(bad_leg, "CALL")
    assert node is None and path == "data.pe"
    assert any("mismatch" in x for x in issues)

    # 2) Missing timestamp array -> FAILED
    df_mt, info_mt = normalize_chunk_response(
        raw_body={"data": {"ce": {"open": [10.0]}}},
        request_params=req,
        calendar=cal,
        expected_trading_days=1,
    )
    assert df_mt.empty and info_mt["status"] == "FAILED"

    # 3) Missing required field (iv) + negative/NaN price + duplicate timestamp -> INCOMPLETE, ALL rows preserved!
    ts_dup = [1672631100, 1672631100, 1672631160]
    body = _make_ce_payload(timestamps=ts_dup, close=[100.0, float("nan"), -5.0], include_iv=False)
    df, info = normalize_chunk_response(
        raw_body=body,
        request_params=req,
        calendar=cal,
        expected_trading_days=2,  # Only 1 observed -> gap flagged
    )
    assert info["status"] == "INCOMPLETE"
    assert "iv" in info["missing_fields"]
    assert len(df) == 3  # NO silent discard!
    assert df["is_duplicate"].sum() == 1
    assert df["is_invalid_record"].sum() == 2  # NaN & negative kept and flagged!
    assert pd.isna(df["close"].iloc[1])  # NO forward-fill!
    assert df["timestamp_epoch"].iloc[0] == 1672631100
    assert df["timestamp_ist"].iloc[0] == "2023-01-02T09:15:00+05:30"


def test_interrupted_download_resumes_and_never_overwrites_raw(tmp_path: Path) -> None:
    class _InterruptibleClient:
        def __init__(self, fail_on_call: int) -> None:
            self.calls = 0
            self.fail_on_call = fail_on_call
            self.archive = RawResponseArchive(tmp_path / "raw")

        def fetch_rolling_options(
            self,
            *,
            from_date: date,
            to_date: date,
            strike: str,
            option_type: str,
            expiry_flag: str = "MONTH",
            expiry_code: int = 1,
            interval_minutes: int = 1,
            security_id: str = "13",
            required_data: list[str] | None = None,
            archive_path: Path | None = None,
            underlying_label: str = "NIFTY",
        ) -> dict[str, Any]:
            self.calls += 1
            if self.calls == self.fail_on_call:
                # Simulate transient failure after HTTP error
                raise RuntimeError("simulated interruption")
            payload = {
                "exchangeSegment": "NSE_FNO",
                "interval": interval_minutes,
                "securityId": security_id,
                "instrument": "OPTIDX",
                "expiryFlag": expiry_flag,
                "expiryCode": expiry_code,
                "strike": strike,
                "drvOptionType": option_type,
                "requiredData": required_data or ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"],
                "fromDate": from_date.isoformat(),
                "toDate": to_date.isoformat(),
            }
            leg_key = "ce" if option_type == "CALL" else "pe"
            body = _make_ce_payload(timestamps=[1672631100], leg_key=leg_key)
            assert archive_path is not None
            saved, sha = self.archive.save(
                path=archive_path,
                endpoint="/charts/rollingoption",
                request_payload=payload,
                http_status=200,
                duration_ms=12.5,
                raw_response=body,
            )
            return {
                "request": payload,
                "response": body,
                "http_status": 200,
                "raw_path": str(saved),
                "sha256": sha,
            }

    cal = _cal()
    c1 = _InterruptibleClient(fail_on_call=2)
    dl1 = HistoricalRollingDownloader(
        client=c1,
        calendar=cal,
        raw_root=tmp_path / "raw",
        processed_root=tmp_path / "processed",
    )
    # 1 day, max_offset=0 -> 2 jobs (ATM CALL, ATM PUT)
    rep1 = dl1.run(
        start_date=date(2023, 1, 2),
        end_date=date(2023, 1, 2),
        max_offset=0,
    )
    assert rep1["status_counts"] == {"COMPLETED": 1, "FAILED": 1}
    assert c1.calls == 2

    # Resume -> must NOT re-call the COMPLETED job, only retry the FAILED job
    c2 = _InterruptibleClient(fail_on_call=99)
    dl2 = HistoricalRollingDownloader(
        client=c2,
        calendar=cal,
        raw_root=tmp_path / "raw",
        processed_root=tmp_path / "processed",
    )
    rep2 = dl2.run(resume=True)
    assert c2.calls == 1
    assert rep2["status_counts"] == {"COMPLETED": 2}
    assert (tmp_path / "processed" / "coverage_report.json").exists()
    assert (tmp_path / "processed" / "coverage_report.md").exists()

    # Verify normalized Parquet stores original request params metadata
    pq_files = list((tmp_path / "processed").rglob("*.parquet"))
    assert len(pq_files) == 2
    meta = pq.read_schema(pq_files[0]).metadata
    assert b"dhan_request_params" in meta
    assert json.loads(meta[b"dhan_request_params"].decode("utf-8"))["interval"] == 1


def test_raw_file_never_overwritten_on_retry(tmp_path: Path) -> None:
    cal = _cal()
    raw_root = tmp_path / "raw"
    existing = raw_root / "NIFTY" / "MONTH" / "ec1" / "1m" / "2023" / "01" / "2023-01-02_to_2023-01-02_CALL_ATM.json"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('{"original": true}', encoding="utf-8")

    class _StubClient:
        def fetch_rolling_options(self, *, archive_path: Path, **kwargs: Any) -> dict[str, Any]:
            assert archive_path.name.endswith(".attempt2.json")
            return {
                "request": {
                    "drvOptionType": "CALL",
                    "expiryFlag": "MONTH",
                    "expiryCode": 1,
                    "strike": "ATM",
                    "interval": 1,
                    "requiredData": ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"],
                },
                "response": _make_ce_payload(timestamps=[1672631100]),
                "http_status": 200,
                "raw_path": str(archive_path),
            }

    dl = HistoricalRollingDownloader(
        client=_StubClient(),
        calendar=cal,
        raw_root=raw_root,
        processed_root=tmp_path / "processed",
    )
    dl.run(start_date=date(2023, 1, 2), end_date=date(2023, 1, 2), max_offset=0, option_types=["CALL"])
    assert json.loads(existing.read_text(encoding="utf-8")) == {"original": True}
    attempt2 = existing.with_name(f"{existing.stem}.attempt2{existing.suffix}")
    assert attempt2.exists()
