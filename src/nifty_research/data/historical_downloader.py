from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.enums import OptionType
from nifty_research.data.dhan_client import split_date_range_chunks
from nifty_research.data.dhan_schemas import ALLOWED_REQUIRED_DATA

IST = ZoneInfo("Asia/Kolkata")


def build_default_strikes(max_offset: int = 10) -> list[str]:
    if max_offset < 0 or max_offset > 10:
        raise ValueError(f"max_offset must be in [0, 10] for NSE index options, got {max_offset}")
    strikes = ["ATM"]
    for i in range(1, max_offset + 1):
        strikes.append(f"ATM+{i}")
    for i in range(1, max_offset + 1):
        strikes.append(f"ATM-{i}")
    return strikes


def deterministic_raw_filename(
    *,
    underlying: str,
    expiry_flag: str,
    expiry_code: int,
    interval_minutes: int,
    from_date: date,
    to_date: date,
    option_type: str,
    strike: str,
) -> Path:
    safe_strike = strike.upper().replace("+", "plus").replace("-", "minus")
    span = f"{from_date.isoformat()}_to_{to_date.isoformat()}"
    return (
        Path(underlying.upper())
        / expiry_flag.upper()
        / f"ec{expiry_code}"
        / f"{interval_minutes}m"
        / f"{from_date.year:04d}"
        / f"{from_date.month:02d}"
        / f"{span}_{option_type.upper()}_{safe_strike}.json"
    )


def build_chunk_job_id(
    *,
    underlying: str,
    expiry_flag: str,
    expiry_code: int,
    interval_minutes: int,
    from_date: date,
    to_date: date,
    option_type: str,
    strike: str,
) -> str:
    return (
        f"{underlying.upper()}|{expiry_flag.upper()}|EC{expiry_code}|{interval_minutes}m|"
        f"{from_date.isoformat()}_{to_date.isoformat()}|{option_type.upper()}|{strike.upper()}"
    )


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    underlying: str = "NIFTY"
    security_id: str = "13"
    exchange_segment: str = "NSE_FNO"
    instrument: str = "OPTIDX"
    expiry_flag: str = "MONTH"
    expiry_code: int = 1
    interval_minutes: int = 1
    from_date: date
    to_date: date
    option_type: str
    strike: str
    required_data: list[str] = Field(default_factory=lambda: list(ALLOWED_REQUIRED_DATA))
    expected_trading_days: int = 0
    observed_trading_days: int = 0
    status: str = "PENDING"  # PENDING | COMPLETED | INCOMPLETE | EMPTY | FAILED
    attempts: int = 0
    http_status: int | None = None
    row_count: int = 0
    invalid_row_count: int = 0
    duplicate_row_count: int = 0
    missing_fields: list[str] = Field(default_factory=list)
    detected_series_path: str | None = None
    raw_file: str | None = None
    raw_sha256: str | None = None
    normalized_file: str | None = None
    request_params: dict[str, Any] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    error_message: str | None = None
    updated_at_utc: str = ""


class DownloadManifest:
    """Atomic, resumable JSON manifest tracking every planned/attempted chunk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: dict[str, ManifestEntry] = {}
        self.created_at_utc: str = datetime.now(timezone.utc).isoformat()
        self.plan_meta: dict[str, Any] = {}
        if self.path.exists():
            self.load()

    def load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.created_at_utc = raw.get("created_at_utc", self.created_at_utc)
        self.plan_meta = raw.get("plan_meta", {})
        self.entries = {
            k: ManifestEntry.model_validate(v)
            for k, v in raw.get("entries", {}).items()
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "plan_meta": self.plan_meta,
            "entries": {k: v.model_dump(mode="json") for k, v in sorted(self.entries.items())},
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def register_plan(self, planned: list[ManifestEntry], meta: dict[str, Any]) -> int:
        self.plan_meta = meta
        added = 0
        for entry in planned:
            if entry.job_id not in self.entries:
                self.entries[entry.job_id] = entry
                added += 1
        self.save()
        return added

    def update(self, entry: ManifestEntry) -> None:
        entry.updated_at_utc = datetime.now(timezone.utc).isoformat()
        self.entries[entry.job_id] = entry
        self.save()


def detect_series_node(
    raw_body: Any,
    option_type: str,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Inspect actual DhanHQ JSON structure before assuming where CE/PE arrays live."""
    issues: list[str] = []
    if not isinstance(raw_body, dict):
        return None, None, [f"Top-level JSON is {type(raw_body).__name__}, expected object"]

    data = raw_body.get("data")
    if data is None:
        return None, None, ["Missing top-level 'data' key"]
    if not isinstance(data, dict):
        return None, None, [f"'data' is {type(data).__name__}, expected object"]

    expected_key = "ce" if option_type.upper() == "CALL" else "pe"
    other_key = "pe" if expected_key == "ce" else "ce"

    if expected_key in data and isinstance(data[expected_key], dict):
        node = data[expected_key]
        if other_key in data and isinstance(data[other_key], dict) and data[other_key].get("timestamp"):
            issues.append(f"Unexpected populated opposite leg '{other_key}' alongside '{expected_key}'")
        return node, f"data.{expected_key}", issues

    if "timestamp" in data:
        issues.append(f"Series returned directly under 'data' instead of 'data.{expected_key}'")
        return data, "data", issues

    if other_key in data and isinstance(data[other_key], dict):
        issues.append(
            f"Option leg mismatch: requested {option_type} ('{expected_key}'), got '{other_key}'"
        )
        return None, f"data.{other_key}", issues

    if not data or (expected_key in data and data[expected_key] is None):
        return {}, f"data.{expected_key}", ["Empty data object returned (no candles)"]

    return None, None, [f"Unrecognized 'data' keys: {sorted(data.keys())}"]


def parse_timestamp_with_epoch(ts_value: Any) -> tuple[int | None, str | None, datetime | None]:
    """Return (original_epoch_seconds, ist_iso_str, ist_naive_datetime)."""
    if isinstance(ts_value, bool) or ts_value is None:
        return None, None, None
    if isinstance(ts_value, (int, float)):
        raw_num = float(ts_value)
        if raw_num <= 0:
            return None, None, None
        epoch_sec = int(raw_num / 1000.0) if raw_num > 1e12 else int(raw_num)
        dt_ist = datetime.fromtimestamp(epoch_sec, tz=timezone.utc).astimezone(IST)
        return epoch_sec, dt_ist.isoformat(), dt_ist.replace(tzinfo=None)
    if isinstance(ts_value, str):
        try:
            dt = datetime.fromisoformat(ts_value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt_ist = dt.replace(tzinfo=IST)
            else:
                dt_ist = dt.astimezone(IST)
            epoch_sec = int(dt_ist.timestamp())
            return epoch_sec, dt_ist.isoformat(), dt_ist.replace(tzinfo=None)
        except ValueError:
            return None, None, None
    return None, None, None


def normalize_chunk_response(
    *,
    raw_body: Any,
    request_params: dict[str, Any],
    calendar: MarketCalendar,
    expected_trading_days: int,
    underlying: str = "NIFTY",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and normalize one chunk WITHOUT discarding invalid rows or forward-filling.

    Returns (normalized_df, inspection_summary).
    """
    option_type = str(request_params.get("drvOptionType", "CALL")).upper()
    opt_short = "CE" if option_type == "CALL" else "PE"
    expiry_flag = str(request_params.get("expiryFlag", "MONTH")).upper()
    expiry_code = int(request_params.get("expiryCode", 1))
    rel_strike = str(request_params.get("strike", "ATM")).upper()
    interval = int(request_params.get("interval", 1))
    required_data = list(request_params.get("requiredData", ALLOWED_REQUIRED_DATA))

    node, series_path, issues = detect_series_node(raw_body, option_type)
    summary: dict[str, Any] = {
        "detected_series_path": series_path,
        "missing_fields": [],
        "row_count": 0,
        "invalid_row_count": 0,
        "duplicate_row_count": 0,
        "observed_trading_days": 0,
        "issues": list(issues),
        "status": "INVALID",
    }
    if node is None:
        summary["status"] = "FAILED"
        return pd.DataFrame(), summary

    timestamps = node.get("timestamp")
    if timestamps is None:
        summary["issues"].append("Missing 'timestamp' array in series node")
        summary["status"] = "FAILED"
        return pd.DataFrame(), summary
    if not isinstance(timestamps, list):
        summary["issues"].append(f"'timestamp' is {type(timestamps).__name__}, expected list")
        summary["status"] = "FAILED"
        return pd.DataFrame(), summary

    n = len(timestamps)
    if n == 0:
        summary["status"] = "EMPTY" if expected_trading_days == 0 else "INCOMPLETE"
        if expected_trading_days > 0:
            summary["issues"].append(f"0 timestamps returned for {expected_trading_days} expected trading days")
        return pd.DataFrame(), summary

    missing_fields: list[str] = []
    length_errors: list[str] = []
    arrays: dict[str, list[Any]] = {}
    for field_name in required_data:
        arr = node.get(field_name)
        if not isinstance(arr, list):
            missing_fields.append(field_name)
            arrays[field_name] = [None] * n
        elif len(arr) != n:
            length_errors.append(f"{field_name}={len(arr)}!=timestamp={n}")
            # Pad with None without discarding rows so caller sees exact failure
            arrays[field_name] = list(arr[:n]) + [None] * max(0, n - len(arr))
        else:
            arrays[field_name] = arr

    summary["missing_fields"] = missing_fields
    if missing_fields:
        summary["issues"].append(f"Missing required fields: {missing_fields}")
    if length_errors:
        summary["issues"].append(f"Array length mismatches: {length_errors}")

    req_json = json.dumps(request_params, sort_keys=True)
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    dup_count = 0
    invalid_count = 0
    observed_dates: set[date] = set()

    for i in range(n):
        epoch_sec, ist_iso, dt_ist = parse_timestamp_with_epoch(timestamps[i])
        flags: list[str] = []
        if dt_ist is None or epoch_sec is None:
            flags.append("INVALID_TIMESTAMP")
            td = None
            expiry_dt = None
        else:
            td = dt_ist.date()
            observed_dates.add(td)
            expiry_dt = calendar.resolve_expiry_for_code(td, expiry_code) if expiry_flag == "MONTH" else None

        def _num(col: str) -> float:
            val = arrays[col][i] if col in arrays else None
            if val is None or isinstance(val, bool):
                return float("nan")
            try:
                return float(val)
            except (TypeError, ValueError):
                return float("nan")

        o, h, l, c = _num("open"), _num("high"), _num("low"), _num("close")
        v, oi = _num("volume"), _num("oi")
        strike, spot = _num("strike"), _num("spot")
        iv_raw = _num("iv")
        vendor_iv = float("nan") if pd.isna(iv_raw) else (iv_raw / 100.0 if iv_raw > 3.0 else iv_raw)

        valid_ohlc = True
        if any(pd.isna(x) for x in (o, h, l, c)):
            valid_ohlc = False
            flags.append("MISSING_OHLC")
        elif min(o, h, l, c) < 0:
            valid_ohlc = False
            flags.append("NEGATIVE_OHLC")
        elif h < max(o, c) or l > min(o, c) or h < l:
            valid_ohlc = False
            flags.append("INVALID_OHLC_ORDER")

        if pd.isna(spot) or spot <= 0:
            flags.append("INVALID_OR_MISSING_SPOT")
        if pd.isna(strike) or strike <= 0:
            flags.append("INVALID_OR_MISSING_STRIKE")
        if pd.isna(vendor_iv) or vendor_iv <= 0:
            flags.append("MISSING_OR_INVALID_IV")

        # Duplicate detection (flag — do NOT silently drop)
        dup_key = (epoch_sec, timestamps[i], rel_strike, opt_short, expiry_code)
        is_dup = dup_key in seen_keys
        if is_dup:
            dup_count += 1
            flags.append("DUPLICATE_TIMESTAMP")
        else:
            seen_keys.add(dup_key)

        is_invalid = (not valid_ohlc) or ("INVALID_TIMESTAMP" in flags) or ("INVALID_OR_MISSING_SPOT" in flags) or ("INVALID_OR_MISSING_STRIKE" in flags)
        if is_invalid:
            invalid_count += 1

        is_stale = (pd.isna(v) or v <= 0) or (valid_ohlc and o == h == l == c)
        if is_stale:
            flags.append("ZERO_VOL_OR_FLAT")

        rows.append(
            {
                "timestamp_epoch": epoch_sec,
                "timestamp_ist": ist_iso,
                "timestamp": dt_ist,
                "trade_date": td,
                "underlying": underlying.upper(),
                "expiry_flag": expiry_flag,
                "expiry_code": expiry_code,
                "expiry_date": expiry_dt,
                "interval_minutes": interval,
                "relative_strike": rel_strike,
                "strike": strike,
                "option_type": opt_short,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "oi": oi,
                "vendor_iv": vendor_iv,
                "spot": spot,
                "is_valid_ohlc": valid_ohlc,
                "is_invalid_record": is_invalid,
                "is_duplicate": is_dup,
                "is_stale": is_stale,
                "quality_flags": ";".join(flags),
                "request_params_json": req_json,
            }
        )

    df = pd.DataFrame(rows)
    obs_days = len(observed_dates)
    summary["row_count"] = n
    summary["invalid_row_count"] = invalid_count
    summary["duplicate_row_count"] = dup_count
    summary["observed_trading_days"] = obs_days

    incomplete_reasons = []
    if missing_fields:
        incomplete_reasons.append("missing_required_fields")
    if length_errors:
        incomplete_reasons.append("array_length_mismatch")
    if invalid_count > 0:
        incomplete_reasons.append(f"invalid_records={invalid_count}")
    if dup_count > 0:
        incomplete_reasons.append(f"duplicate_rows={dup_count}")
    if expected_trading_days > 0 and obs_days < expected_trading_days:
        incomplete_reasons.append(f"trading_day_gap={obs_days}/{expected_trading_days}")
        summary["issues"].append(f"Observed {obs_days}/{expected_trading_days} expected trading days")

    summary["status"] = "INCOMPLETE" if incomplete_reasons else "COMPLETED"
    return df, summary


class HistoricalRollingDownloader:
    """Robust, resumable 1-minute NIFTY expired rolling options downloader.

    - Stores immutable raw JSON responses under `data/raw/dhan/` (never overwrites).
    - Stores normalized Parquet datasets under `data/processed/` (never forward-fills
      and never silently discards invalid rows).
    - Tracks every chunk in `data/raw/dhan/download_manifest.json` + optional coverage reports.
    """

    def __init__(
        self,
        *,
        client: Any,
        calendar: MarketCalendar,
        raw_root: str | Path = "data/raw/dhan",
        processed_root: str | Path = "data/processed",
        underlying: str = "NIFTY",
        security_id: str = "13",
        exchange_segment: str = "NSE_FNO",
        instrument: str = "OPTIDX",
        compression: str = "zstd",
    ) -> None:
        self.client = client
        self.calendar = calendar
        self.raw_root = Path(raw_root)
        self.processed_root = Path(processed_root)
        self.underlying = underlying.upper()
        self.security_id = str(security_id)
        self.exchange_segment = exchange_segment
        self.instrument = instrument
        self.compression = compression
        self.manifest = DownloadManifest(self.raw_root / "download_manifest.json")

    def plan_jobs(
        self,
        *,
        start_date: date,
        end_date: date,
        expiry_flag: str = "MONTH",
        expiry_code: int = 1,
        interval_minutes: int = 1,
        max_offset: int = 10,
        chunk_days: int = 30,
        option_types: list[str] | None = None,
        required_data: list[str] | None = None,
    ) -> list[ManifestEntry]:
        chunks = split_date_range_chunks(start_date, end_date, max_days=chunk_days)
        strikes = build_default_strikes(max_offset=max_offset)
        opt_types = [o.upper() for o in (option_types or ["CALL", "PUT"])]
        req_fields = list(required_data or ALLOWED_REQUIRED_DATA)

        entries: list[ManifestEntry] = []
        for c_start, c_end in chunks:
            exp_days = len(self.calendar.trading_days_between(c_start, c_end))
            for opt in opt_types:
                for strike in strikes:
                    jid = build_chunk_job_id(
                        underlying=self.underlying,
                        expiry_flag=expiry_flag,
                        expiry_code=expiry_code,
                        interval_minutes=interval_minutes,
                        from_date=c_start,
                        to_date=c_end,
                        option_type=opt,
                        strike=strike,
                    )
                    entries.append(
                        ManifestEntry(
                            job_id=jid,
                            underlying=self.underlying,
                            security_id=self.security_id,
                            exchange_segment=self.exchange_segment,
                            instrument=self.instrument,
                            expiry_flag=expiry_flag.upper(),
                            expiry_code=expiry_code,
                            interval_minutes=interval_minutes,
                            from_date=c_start,
                            to_date=c_end,
                            option_type=opt,
                            strike=strike,
                            required_data=req_fields,
                            expected_trading_days=exp_days,
                            status="PENDING",
                        )
                    )
        return entries

    def _safe_non_overwriting_path(self, rel_path: Path) -> Path:
        base = self.raw_root / rel_path
        if not base.exists():
            return base
        # Never overwrite existing raw file; create versioned retry file
        idx = 2
        while True:
            candidate = base.with_name(f"{base.stem}.attempt{idx}{base.suffix}")
            if not candidate.exists():
                return candidate
            idx += 1

    def _write_processed_chunk(self, df: pd.DataFrame, entry: ManifestEntry) -> Path:
        safe_strike = entry.strike.upper().replace("+", "plus").replace("-", "minus")
        out_path = (
            self.processed_root
            / entry.underlying.upper()
            / entry.expiry_flag.upper()
            / f"ec{entry.expiry_code}"
            / f"{entry.interval_minutes}m"
            / f"{entry.from_date.year:04d}"
            / f"{entry.from_date.month:02d}"
            / f"{entry.from_date.isoformat()}_to_{entry.to_date.isoformat()}_{entry.option_type}_{safe_strike}.parquet"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df, preserve_index=False)
        existing_meta = dict(table.schema.metadata or {})
        existing_meta[b"dhan_request_params"] = json.dumps(entry.request_params, sort_keys=True).encode("utf-8")
        existing_meta[b"dhan_raw_sha256"] = (entry.raw_sha256 or "").encode("utf-8")
        table = table.replace_schema_metadata(existing_meta)
        tmp = out_path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression=self.compression)
        tmp.replace(out_path)
        return out_path

    def run(
        self,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        resume: bool = False,
        dry_run: bool = False,
        expiry_flag: str = "MONTH",
        expiry_code: int = 1,
        interval_minutes: int = 1,
        max_offset: int = 10,
        chunk_days: int = 30,
        option_types: list[str] | None = None,
        today: date | None = None,
    ) -> dict[str, Any]:
        """Execute or dry-run a chunked historical download and return coverage report."""
        ref_today = today or date.today()
        five_yr_cutoff = ref_today - timedelta(days=365 * 5)
        warnings: list[str] = []

        if resume and (start_date is None or end_date is None):
            if not self.manifest.entries:
                raise ValueError(
                    f"Cannot --resume: no existing manifest found at {self.manifest.path}. "
                    "Provide --start and --end first."
                )
        else:
            if start_date is None or end_date is None:
                raise ValueError("Both --start and --end are required unless using --resume.")
            if start_date < five_yr_cutoff:
                warnings.append(
                    f"start_date {start_date} is earlier than Dhan's ~5-year lookback cutoff ({five_yr_cutoff}); older chunks may return empty/incomplete."
                )
            planned = self.plan_jobs(
                start_date=start_date,
                end_date=end_date,
                expiry_flag=expiry_flag,
                expiry_code=expiry_code,
                interval_minutes=interval_minutes,
                max_offset=max_offset,
                chunk_days=chunk_days,
                option_types=option_types,
            )
            if dry_run:
                return self._build_dry_run_report(planned, warnings=warnings)
            self.manifest.register_plan(
                planned,
                meta={
                    "start_date": start_date.isoformat(),
                    "end_date": end_date.isoformat(),
                    "expiry_flag": expiry_flag.upper(),
                    "expiry_code": expiry_code,
                    "interval_minutes": interval_minutes,
                    "max_offset": max_offset,
                    "chunk_days": chunk_days,
                },
            )

        if dry_run:
            pending = [e for e in self.manifest.entries.values() if e.status != "COMPLETED"]
            return self._build_dry_run_report(pending, warnings=warnings)

        # Execute serially (respects Dhan rate limits, zero uncontrolled parallelism)
        for job_id in sorted(self.manifest.entries.keys()):
            entry = self.manifest.entries[job_id]
            if entry.status == "COMPLETED":
                continue

            entry.attempts += 1
            rel_path = deterministic_raw_filename(
                underlying=entry.underlying,
                expiry_flag=entry.expiry_flag,
                expiry_code=entry.expiry_code,
                interval_minutes=entry.interval_minutes,
                from_date=entry.from_date,
                to_date=entry.to_date,
                option_type=entry.option_type,
                strike=entry.strike,
            )
            # If raw file exists and status was never completed, preserve old file and archive retry separately
            target_raw = self._safe_non_overwriting_path(rel_path)

            try:
                result = self.client.fetch_rolling_options(
                    from_date=entry.from_date,
                    to_date=entry.to_date,
                    strike=entry.strike,
                    option_type=entry.option_type,
                    expiry_flag=entry.expiry_flag,
                    expiry_code=entry.expiry_code,
                    interval_minutes=entry.interval_minutes,
                    security_id=entry.security_id,
                    required_data=entry.required_data,
                    archive_path=target_raw,
                    underlying_label=entry.underlying,
                )
                entry.request_params = result.get("request", {})
                entry.http_status = result.get("http_status")
                entry.raw_file = result.get("raw_path") or str(target_raw)
                entry.raw_sha256 = result.get("sha256")
                entry.error_message = None

                # If a mock/stub client didn't write the file via RawResponseArchive, save it immutably now
                if not Path(entry.raw_file).exists():
                    target_raw.parent.mkdir(parents=True, exist_ok=True)
                    encoded = json.dumps(
                        {
                            "request": entry.request_params,
                            "http_status": entry.http_status,
                            "response": result.get("response"),
                        },
                        indent=2,
                        sort_keys=True,
                    ).encode("utf-8")
                    tmp = target_raw.with_suffix(".json.tmp")
                    tmp.write_bytes(encoded)
                    tmp.replace(target_raw)
                    entry.raw_file = str(target_raw)
                    entry.raw_sha256 = hashlib.sha256(encoded).hexdigest()

                df, info = normalize_chunk_response(
                    raw_body=result.get("response"),
                    request_params=entry.request_params
                    or {
                        "drvOptionType": entry.option_type,
                        "expiryFlag": entry.expiry_flag,
                        "expiryCode": entry.expiry_code,
                        "strike": entry.strike,
                        "interval": entry.interval_minutes,
                        "requiredData": entry.required_data,
                    },
                    calendar=self.calendar,
                    expected_trading_days=entry.expected_trading_days,
                    underlying=entry.underlying,
                )
                entry.detected_series_path = info["detected_series_path"]
                entry.missing_fields = info["missing_fields"]
                entry.row_count = info["row_count"]
                entry.invalid_row_count = info["invalid_row_count"]
                entry.duplicate_row_count = info["duplicate_row_count"]
                entry.observed_trading_days = info["observed_trading_days"]
                entry.issues = info["issues"]
                entry.status = info["status"]

                if not df.empty:
                    out_pq = self._write_processed_chunk(df, entry)
                    entry.normalized_file = str(out_pq)

            except Exception as exc:
                entry.status = "FAILED"
                entry.error_message = str(exc)[:1000]
                if target_raw.exists() and not entry.raw_file:
                    entry.raw_file = str(target_raw)

            # Persist manifest immediately after every chunk for crash-safe resumption
            self.manifest.update(entry)

        return self.generate_coverage_report(warnings=warnings)

    def _build_dry_run_report(
        self,
        planned: list[ManifestEntry],
        *,
        warnings: list[str],
    ) -> dict[str, Any]:
        chunks = sorted({(e.from_date.isoformat(), e.to_date.isoformat()) for e in planned})
        strikes = sorted({e.strike for e in planned})
        opt_types = sorted({e.option_type for e in planned})
        return {
            "mode": "DRY_RUN",
            "total_requests_planned": len(planned),
            "date_chunks": [{"from": c[0], "to": c[1]} for c in chunks],
            "num_date_chunks": len(chunks),
            "option_types": opt_types,
            "strikes": strikes,
            "num_strikes": len(strikes),
            "raw_root": str(self.raw_root),
            "processed_root": str(self.processed_root),
            "manifest_path": str(self.manifest.path),
            "warnings": warnings,
            "sample_filenames": [
                str(
                    self.raw_root
                    / deterministic_raw_filename(
                        underlying=e.underlying,
                        expiry_flag=e.expiry_flag,
                        expiry_code=e.expiry_code,
                        interval_minutes=e.interval_minutes,
                        from_date=e.from_date,
                        to_date=e.to_date,
                        option_type=e.option_type,
                        strike=e.strike,
                    )
                )
                for e in planned[:4]
            ],
        }

    def generate_coverage_report(self, *, warnings: list[str] | None = None) -> dict[str, Any]:
        entries = list(self.manifest.entries.values())
        by_status: dict[str, int] = {}
        for e in entries:
            by_status[e.status] = by_status.get(e.status, 0) + 1

        total_rows = sum(e.row_count for e in entries)
        total_invalid = sum(e.invalid_row_count for e in entries)
        total_dups = sum(e.duplicate_row_count for e in entries)
        expected_td = sum(e.expected_trading_days for e in entries)
        observed_td = sum(e.observed_trading_days for e in entries)
        td_cov_pct = (observed_td / expected_td * 100.0) if expected_td > 0 else 0.0

        incomplete_or_failed = [
            {
                "job_id": e.job_id,
                "status": e.status,
                "observed_trading_days": e.observed_trading_days,
                "expected_trading_days": e.expected_trading_days,
                "missing_fields": e.missing_fields,
                "invalid_row_count": e.invalid_row_count,
                "duplicate_row_count": e.duplicate_row_count,
                "issues": e.issues,
                "error_message": e.error_message,
            }
            for e in sorted(entries, key=lambda x: x.job_id)
            if e.status != "COMPLETED"
        ]

        report = {
            "mode": "EXECUTED",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_path": str(self.manifest.path),
            "total_jobs": len(entries),
            "status_counts": dict(sorted(by_status.items())),
            "total_rows": total_rows,
            "total_invalid_rows_flagged": total_invalid,
            "total_duplicate_rows_flagged": total_dups,
            "expected_trading_day_slots": expected_td,
            "observed_trading_day_slots": observed_td,
            "trading_day_coverage_pct": round(td_cov_pct, 2),
            "warnings": warnings or [],
            "gaps_and_errors": incomplete_or_failed[:100],
        }

        self.processed_root.mkdir(parents=True, exist_ok=True)
        (self.processed_root / "coverage_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        md_lines = [
            "# DhanHQ Historical Download Coverage Report",
            "",
            f"- **Manifest:** `{report['manifest_path']}`",
            f"- **Total Jobs:** {report['total_jobs']}",
            f"- **Status Counts:** `{report['status_counts']}`",
            f"- **Total Bars:** {total_rows:,}",
            f"- **Flagged Invalid Rows (preserved, NOT discarded):** {total_invalid:,}",
            f"- **Flagged Duplicate Rows (preserved, NOT silently dropped):** {total_dups:,}",
            f"- **Trading-Day Slot Coverage:** {observed_td:,} / {expected_td:,} ({td_cov_pct:.2f}%)",
        ]
        if warnings:
            md_lines.extend(["", "## Warnings"] + [f"- {w}" for w in warnings])
        if incomplete_or_failed:
            md_lines.extend(["", "## Incomplete / Failed / Empty Jobs (up to 25 shown)"])
            for item in incomplete_or_failed[:25]:
                md_lines.append(
                    f"- `{item['job_id']}` — **{item['status']}** "
                    f"(days {item['observed_trading_days']}/{item['expected_trading_days']}, "
                    f"issues={item['issues'] or item['error_message']})"
                )
        (self.processed_root / "coverage_report.md").write_text(
            "\n".join(md_lines) + "\n", encoding="utf-8"
        )
        return report
