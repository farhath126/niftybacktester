from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Protocol

from nifty_research.core.enums import JobStatus
from nifty_research.core.metadata_db import MetadataDB
from nifty_research.data.dhan_client import split_date_range_chunks


class RollingClientProtocol(Protocol):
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
    ) -> dict: ...


def build_job_key(
    *,
    underlying: str,
    expiry_flag: str,
    expiry_code: int,
    option_type: str,
    relative_strike: str,
    interval_minutes: int,
    trade_date: date,
    to_date: date | None = None,
) -> str:
    span = trade_date.isoformat() if (to_date is None or to_date == trade_date) else f"{trade_date.isoformat()}..{to_date.isoformat()}"
    return (
        f"{underlying}|{expiry_flag.upper()}|EC{expiry_code}|{option_type.upper()}|"
        f"{relative_strike.upper()}|{interval_minutes}m|{span}"
    )


def _estimate_bar_count(envelope: dict) -> int:
    if isinstance(envelope.get("row_count"), int):
        return envelope["row_count"]
    resp = envelope.get("response", envelope)
    data = resp.get("data", resp)
    if not isinstance(data, dict):
        return 0
    for leg_key in ("ce", "pe"):
        node = data.get(leg_key)
        if isinstance(node, dict) and isinstance(node.get("timestamp"), list):
            return len(node["timestamp"])
    if isinstance(data.get("timestamp"), list):
        return len(data["timestamp"])
    return 0


class IncrementalDownloader:
    """Resumable downloader storing immutable raw JSON payloads + DuckDB checkpoints.

    Supports both day-by-day matrices and <=30-day chunked windows.
    """

    def __init__(
        self,
        client: RollingClientProtocol,
        db: MetadataDB,
        raw_dir: str | Path,
        underlying: str = "NIFTY",
    ) -> None:
        self.client = client
        self.db = db
        self.raw_dir = Path(raw_dir)
        self.underlying = underlying
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def _raw_path(
        self,
        expiry_flag: str,
        expiry_code: int,
        option_type: str,
        relative_strike: str,
        interval_minutes: int,
        from_date: date,
        to_date: date,
    ) -> Path:
        safe_strike = relative_strike.replace("+", "plus").replace("-", "minus")
        span = (
            from_date.isoformat()
            if from_date == to_date
            else f"{from_date.isoformat()}_to_{to_date.isoformat()}"
        )
        return (
            self.raw_dir
            / self.underlying
            / expiry_flag.upper()
            / f"ec{expiry_code}"
            / f"{interval_minutes}m"
            / f"{from_date.year:04d}"
            / f"{from_date.month:02d}"
            / f"{span}_{option_type.upper()}_{safe_strike}.json"
        )

    def _fetch_and_record(
        self,
        *,
        from_date: date,
        to_date: date,
        rel_strike: str,
        opt_type: str,
        expiry_flag: str,
        expiry_code: int,
        interval_minutes: int,
        skip_completed: bool,
    ) -> str:
        key = build_job_key(
            underlying=self.underlying,
            expiry_flag=expiry_flag,
            expiry_code=expiry_code,
            option_type=opt_type,
            relative_strike=rel_strike,
            interval_minutes=interval_minutes,
            trade_date=from_date,
            to_date=to_date,
        )
        prev_status = self.db.get_job_status(key)
        if skip_completed and prev_status in {JobStatus.COMPLETED.value, JobStatus.EMPTY.value}:
            return "skipped"

        try:
            envelope = self.client.fetch_rolling_options(
                from_date=from_date,
                to_date=to_date,
                strike=rel_strike,
                option_type=opt_type,
                expiry_flag=expiry_flag,
                expiry_code=expiry_code,
                interval_minutes=interval_minutes,
            )
            raw_path_str = envelope.get("raw_path")
            digest = envelope.get("sha256")
            if not raw_path_str:
                envelope["fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
                encoded = json.dumps(envelope, sort_keys=True).encode("utf-8")
                digest = hashlib.sha256(encoded).hexdigest()
                out_path = self._raw_path(
                    expiry_flag, expiry_code, opt_type, rel_strike, interval_minutes, from_date, to_date
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = out_path.with_suffix(".json.tmp")
                tmp_path.write_bytes(encoded)
                tmp_path.replace(out_path)
                raw_path_str = str(out_path)

            n_rows = _estimate_bar_count(envelope)
            status = JobStatus.COMPLETED if n_rows > 0 else JobStatus.EMPTY
            self.db.upsert_download_job(
                job_key=key,
                endpoint="/charts/rollingoption",
                underlying=self.underlying,
                expiry_flag=expiry_flag.upper(),
                expiry_code=expiry_code,
                option_type=opt_type.upper(),
                relative_strike=rel_strike.upper(),
                interval_minutes=interval_minutes,
                trade_date=from_date,
                status=status,
                row_count=n_rows,
                raw_path=raw_path_str,
                sha256=digest,
                error_message=None,
            )
            return "completed" if status == JobStatus.COMPLETED else "empty"
        except Exception as exc:
            self.db.upsert_download_job(
                job_key=key,
                endpoint="/charts/rollingoption",
                underlying=self.underlying,
                expiry_flag=expiry_flag.upper(),
                expiry_code=expiry_code,
                option_type=opt_type.upper(),
                relative_strike=rel_strike.upper(),
                interval_minutes=interval_minutes,
                trade_date=from_date,
                status=JobStatus.FAILED,
                error_message=str(exc)[:1000],
            )
            return "failed"

    def download_day_matrix(
        self,
        *,
        trading_days: list[date],
        relative_strikes: list[str],
        option_types: list[str] = ["CALL", "PUT"],
        expiry_flag: str = "MONTH",
        expiry_code: int = 2,
        interval_minutes: int = 5,
        skip_completed: bool = True,
    ) -> dict[str, int]:
        stats = {"completed": 0, "empty": 0, "skipped": 0, "failed": 0}
        for td in trading_days:
            for opt_type in option_types:
                for rel_strike in relative_strikes:
                    outcome = self._fetch_and_record(
                        from_date=td,
                        to_date=td,
                        rel_strike=rel_strike,
                        opt_type=opt_type,
                        expiry_flag=expiry_flag,
                        expiry_code=expiry_code,
                        interval_minutes=interval_minutes,
                        skip_completed=skip_completed,
                    )
                    stats[outcome] += 1
        return stats

    def download_chunked_range(
        self,
        *,
        from_date: date,
        to_date: date,
        relative_strikes: list[str],
        option_types: list[str] = ["CALL", "PUT"],
        expiry_flag: str = "MONTH",
        expiry_code: int = 1,
        interval_minutes: int = 1,
        chunk_days: int = 30,
        skip_completed: bool = True,
    ) -> dict[str, int]:
        """Download serially in <=30 calendar-day chunks (respects Dhan limits, resumable)."""
        stats = {"completed": 0, "empty": 0, "skipped": 0, "failed": 0}
        for c_start, c_end in split_date_range_chunks(from_date, to_date, max_days=chunk_days):
            for opt_type in option_types:
                for rel_strike in relative_strikes:
                    outcome = self._fetch_and_record(
                        from_date=c_start,
                        to_date=c_end,
                        rel_strike=rel_strike,
                        opt_type=opt_type,
                        expiry_flag=expiry_flag,
                        expiry_code=expiry_code,
                        interval_minutes=interval_minutes,
                        skip_completed=skip_completed,
                    )
                    stats[outcome] += 1
        return stats
