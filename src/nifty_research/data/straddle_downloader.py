from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nifty_research.core.config import BaseConfig
from nifty_research.data.dhan_client import (
    DhanAuthError,
    DhanIntegrationError,
    DhanRollingOptionsClient,
)
from nifty_research.data.dhan_schemas import ALLOWED_REQUIRED_DATA, sanitize_text

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc

INTRADAY_RAW_ROOT = Path("data/raw/dhan_intraday")
INTRADAY_PROCESSED_ROOT = Path("data/processed/dhan_intraday")
JOBS_ROOT = INTRADAY_PROCESSED_ROOT / "jobs"
MANIFEST_DB_PATH = JOBS_ROOT / "manifest.sqlite"
PROGRESS_JSON_PATH = JOBS_ROOT / "progress.json"
STOP_FLAG_PATH = JOBS_ROOT / "stop.flag"
LOG_JSONL_PATH = JOBS_ROOT / "download_log.jsonl"
PID_FILE_PATH = JOBS_ROOT / "downloader.pid"


def build_strike_offsets(max_offset: int) -> list[str]:
    if max_offset < 0 or max_offset > 10:
        raise ValueError(f"max_offset must be in [0, 10], got {max_offset}")
    out = ["ATM"]
    for i in range(1, max_offset + 1):
        out.append(f"ATM+{i}")
        out.append(f"ATM-{i}")
    return out


def build_weekday_chunks(start_date: date, end_date: date) -> list[tuple[date, date]]:
    """Group weekdays into <=2-calendar-day chunks accepted by DhanHQ live API.

    DhanHQ's live /v2/charts/rollingoption rejects (toDate - fromDate) > 1 day.
    Pairing consecutive weekdays (e.g. Mon-Tue, Wed-Thu, Fri) cuts API calls by ~40%
    compared to single-day fetches and skips pure Sat-Sun weekends automatically.
    """
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")
    chunks: list[tuple[date, date]] = []
    cur = start_date
    while cur <= end_date:
        if cur.weekday() >= 5:
            cur += timedelta(days=1)
            continue
        nxt = cur + timedelta(days=1)
        if nxt <= end_date and nxt.weekday() < 5:
            chunks.append((cur, nxt))
            cur = nxt + timedelta(days=1)
        else:
            chunks.append((cur, cur))
            cur += timedelta(days=1)
    return chunks


def raw_json_path(
    *,
    underlying: str,
    expiry_flag: str,
    expiry_code: int,
    from_date: date,
    to_date: date,
    option_type: str,
    strike: str,
    raw_root: Path = INTRADAY_RAW_ROOT,
) -> Path:
    safe_strike = strike.upper().replace("+", "plus").replace("-", "minus")
    return (
        raw_root
        / underlying.upper()
        / expiry_flag.upper()
        / f"ec{expiry_code}"
        / "1m"
        / f"{from_date.year:04d}"
        / f"{from_date.month:02d}"
        / f"{from_date.isoformat()}_to_{to_date.isoformat()}_{option_type.upper()}_{safe_strike}.json"
    )


def month_parquet_path(
    *,
    underlying: str,
    expiry_flag: str,
    expiry_code: int,
    year: int,
    month: int,
    processed_root: Path = INTRADAY_PROCESSED_ROOT,
) -> Path:
    return (
        processed_root
        / underlying.upper()
        / expiry_flag.upper()
        / f"ec{expiry_code}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / "bars.parquet"
    )


def make_job_id(
    *,
    underlying: str,
    expiry_flag: str,
    expiry_code: int,
    from_date: date,
    to_date: date,
    option_type: str,
    strike: str,
) -> str:
    return (
        f"{underlying.upper()}|{expiry_flag.upper()}|EC{expiry_code}|"
        f"{from_date.isoformat()}_{to_date.isoformat()}|{option_type.upper()}|{strike.upper()}"
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def append_log_event(event: dict[str, Any], log_path: Path = LOG_JSONL_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"ts": datetime.now(IST).isoformat(timespec="seconds"), **event}, default=str)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def read_recent_logs(limit: int = 80, log_path: Path = LOG_JSONL_PATH) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[dict[str, Any]] = []
    for ln in lines[-limit:]:
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def read_progress_snapshot(path: Path = PROGRESS_JSON_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"state": "IDLE"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "IDLE"}


def is_downloader_pid_alive(pid_path: Path = PID_FILE_PATH) -> tuple[bool, int | None]:
    if not pid_path.exists():
        return False, None
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return True, pid
    except Exception:
        return False, None


class IntradayManifestStore:
    """SQLite WAL manifest store so Streamlit reads progress lock-free while worker writes."""

    def __init__(self, db_path: Path = MANIFEST_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    underlying TEXT NOT NULL,
                    expiry_flag TEXT NOT NULL,
                    expiry_code INTEGER NOT NULL,
                    from_date TEXT NOT NULL,
                    to_date TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    month INTEGER NOT NULL,
                    option_type TEXT NOT NULL,
                    strike TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    row_count INTEGER NOT NULL DEFAULT 0,
                    http_status INTEGER,
                    raw_path TEXT,
                    error_message TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_ym ON jobs(expiry_flag, expiry_code, year, month, status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(expiry_flag, expiry_code, status);"
            )

    def seed_jobs(
        self,
        *,
        underlying: str = "NIFTY",
        expiry_flag: str = "WEEK",
        expiry_code: int = 1,
        start_date: date,
        end_date: date,
        max_offset: int = 4,
    ) -> int:
        chunks = build_weekday_chunks(start_date, end_date)
        strikes = build_strike_offsets(max_offset)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        rows: list[tuple[Any, ...]] = []
        for fd, td in chunks:
            for opt in ("CALL", "PUT"):
                for st in strikes:
                    jid = make_job_id(
                        underlying=underlying,
                        expiry_flag=expiry_flag,
                        expiry_code=expiry_code,
                        from_date=fd,
                        to_date=td,
                        option_type=opt,
                        strike=st,
                    )
                    rp = str(
                        raw_json_path(
                            underlying=underlying,
                            expiry_flag=expiry_flag,
                            expiry_code=expiry_code,
                            from_date=fd,
                            to_date=td,
                            option_type=opt,
                            strike=st,
                        )
                    )
                    rows.append(
                        (
                            jid,
                            underlying.upper(),
                            expiry_flag.upper(),
                            expiry_code,
                            fd.isoformat(),
                            td.isoformat(),
                            fd.year,
                            fd.month,
                            opt,
                            st,
                            "PENDING",
                            rp,
                            now,
                        )
                    )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO jobs (
                    job_id, underlying, expiry_flag, expiry_code,
                    from_date, to_date, year, month,
                    option_type, strike, status, raw_path, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def mark_job(
        self,
        job_id: str,
        *,
        status: str,
        row_count: int = 0,
        http_status: int | None = None,
        raw_path: str | None = None,
        error_message: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                   SET status = ?,
                       attempts = attempts + 1,
                       row_count = ?,
                       http_status = ?,
                       raw_path = COALESCE(?, raw_path),
                       error_message = ?,
                       updated_at = ?
                 WHERE job_id = ?
                """,
                (status, row_count, http_status, raw_path, error_message, now, job_id),
            )

    def reset_failed(self, *, expiry_flag: str, expiry_code: int) -> int:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status='PENDING', error_message=NULL, updated_at=? "
                "WHERE expiry_flag=? AND expiry_code=? AND status='FAILED'",
                (now, expiry_flag.upper(), expiry_code),
            )
            return int(cur.rowcount or 0)

    def fetch_pending(
        self,
        *,
        expiry_flag: str,
        expiry_code: int,
        start_date: date,
        end_date: date,
        max_offset: int,
        order: str = "newest",
        retry_failed: bool = False,
    ) -> list[dict[str, Any]]:
        allowed_strikes = build_strike_offsets(max_offset)
        placeholders = ",".join("?" for _ in allowed_strikes)
        statuses = ("PENDING", "FAILED") if retry_failed else ("PENDING",)
        st_placeholders = ",".join("?" for _ in statuses)
        sort_dir = "DESC" if order == "newest" else "ASC"
        sql = f"""
            SELECT * FROM jobs
             WHERE expiry_flag = ?
               AND expiry_code = ?
               AND from_date >= ?
               AND from_date <= ?
               AND strike IN ({placeholders})
               AND status IN ({st_placeholders})
             ORDER BY from_date {sort_dir}, option_type ASC, strike ASC
        """
        params: list[Any] = [
            expiry_flag.upper(),
            expiry_code,
            start_date.isoformat(),
            end_date.isoformat(),
            *allowed_strikes,
            *statuses,
        ]
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def summary_counts(
        self,
        *,
        expiry_flag: str = "WEEK",
        expiry_code: int = 1,
        max_offset: int | None = None,
    ) -> dict[str, int]:
        params: list[Any] = [expiry_flag.upper(), expiry_code]
        extra = ""
        if max_offset is not None:
            strikes = build_strike_offsets(max_offset)
            extra = f" AND strike IN ({','.join('?' for _ in strikes)})"
            params.extend(strikes)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT status, COUNT(*) AS cnt, COALESCE(SUM(row_count),0) AS rows "
                f"FROM jobs WHERE expiry_flag=? AND expiry_code=?{extra} GROUP BY status",
                params,
            ).fetchall()
        out = {"PENDING": 0, "COMPLETED": 0, "EMPTY": 0, "FAILED": 0, "TOTAL_ROWS": 0}
        for r in rows:
            out[str(r["status"])] = int(r["cnt"])
            out["TOTAL_ROWS"] += int(r["rows"])
        out["TOTAL"] = out["PENDING"] + out["COMPLETED"] + out["EMPTY"] + out["FAILED"]
        out["DONE"] = out["COMPLETED"] + out["EMPTY"]
        return out

    def monthly_coverage_df(
        self,
        *,
        expiry_flag: str = "WEEK",
        expiry_code: int = 1,
        max_offset: int | None = None,
    ) -> pd.DataFrame:
        params: list[Any] = [expiry_flag.upper(), expiry_code]
        extra = ""
        if max_offset is not None:
            strikes = build_strike_offsets(max_offset)
            extra = f" AND strike IN ({','.join('?' for _ in strikes)})"
            params.extend(strikes)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT year, month, status, COUNT(*) AS cnt, COALESCE(SUM(row_count), 0) AS bars
                  FROM jobs
                 WHERE expiry_flag=? AND expiry_code=?{extra}
                 GROUP BY year, month, status
                 ORDER BY year, month
                """,
                params,
            ).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=["year", "month", "total", "completed", "empty", "failed", "pending", "pct_done", "bars"]
            )
        buckets: dict[tuple[int, int], dict[str, int]] = {}
        for r in rows:
            key = (int(r["year"]), int(r["month"]))
            b = buckets.setdefault(
                key,
                {"completed": 0, "empty": 0, "failed": 0, "pending": 0, "bars": 0},
            )
            st = str(r["status"]).lower()
            if st in b:
                b[st] += int(r["cnt"])
            b["bars"] += int(r["bars"])
        recs = []
        for (yr, mo), b in sorted(buckets.items()):
            tot = b["completed"] + b["empty"] + b["failed"] + b["pending"]
            done = b["completed"] + b["empty"]
            recs.append(
                {
                    "year": yr,
                    "month": mo,
                    "total": tot,
                    "completed": b["completed"],
                    "empty": b["empty"],
                    "failed": b["failed"],
                    "pending": b["pending"],
                    "pct_done": (done / tot * 100.0) if tot else 0.0,
                    "bars": b["bars"],
                }
            )
        return pd.DataFrame(recs)


def parse_raw_rolling_json(raw_file: Path, *, relative_offset: str, option_type_hint: str) -> pd.DataFrame:
    """Parse one raw Dhan rollingoption JSON file into flat 1-minute bar records."""
    if not raw_file.exists():
        return pd.DataFrame()
    try:
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame()

    data_blk = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data_blk, dict):
        return pd.DataFrame()

    key = "ce" if option_type_hint.upper() == "CALL" else "pe"
    opt_label = "CE" if key == "ce" else "PE"
    series = data_blk.get(key)
    if not isinstance(series, dict):
        return pd.DataFrame()

    ts_list = series.get("timestamp") or []
    n = len(ts_list)
    if n == 0:
        return pd.DataFrame()

    def _col(name: str) -> list[Any]:
        arr = series.get(name)
        if not isinstance(arr, list):
            return [None] * n
        if len(arr) < n:
            return list(arr) + [None] * (n - len(arr))
        return arr[:n]

    dt_utc = pd.to_datetime(ts_list, unit="s", utc=True, errors="coerce")
    dt_ist = dt_utc.tz_convert(IST)

    df = pd.DataFrame(
        {
            "epoch_ts": pd.to_numeric(ts_list, errors="coerce"),
            "timestamp_ist": dt_ist.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "trade_date": dt_ist.strftime("%Y-%m-%d"),
            "time_ist": dt_ist.strftime("%H:%M"),
            "option_type": opt_label,
            "relative_offset": relative_offset.upper(),
            "strike": pd.to_numeric(_col("strike"), errors="coerce"),
            "open": pd.to_numeric(_col("open"), errors="coerce"),
            "high": pd.to_numeric(_col("high"), errors="coerce"),
            "low": pd.to_numeric(_col("low"), errors="coerce"),
            "close": pd.to_numeric(_col("close"), errors="coerce"),
            "volume": pd.Series(pd.to_numeric(_col("volume"), errors="coerce")).fillna(0.0).to_numpy(),
            "oi": pd.Series(pd.to_numeric(_col("oi"), errors="coerce")).fillna(0.0).to_numpy(),
            "iv": pd.to_numeric(_col("iv"), errors="coerce"),
            "spot": pd.to_numeric(_col("spot"), errors="coerce"),
            "source_file": raw_file.name,
        }
    )
    df = df.dropna(subset=["epoch_ts", "strike", "close"]).copy()
    df["epoch_ts"] = df["epoch_ts"].astype("int64")
    df["strike"] = df["strike"].round(2)
    return df


def rebuild_month_parquet(
    *,
    underlying: str = "NIFTY",
    expiry_flag: str = "WEEK",
    expiry_code: int = 1,
    year: int,
    month: int,
    raw_root: Path = INTRADAY_RAW_ROOT,
    processed_root: Path = INTRADAY_PROCESSED_ROOT,
) -> tuple[int, Path | None]:
    """Normalize all raw JSON files for a (year, month) into one deduplicated Parquet file."""
    ym_dir = raw_root / underlying.upper() / expiry_flag.upper() / f"ec{expiry_code}" / "1m" / f"{year:04d}" / f"{month:02d}"
    if not ym_dir.exists():
        return 0, None
    frames: list[pd.DataFrame] = []
    for jf in sorted(ym_dir.glob("*.json")):
        stem = jf.stem
        # Expected: YYYY-MM-DD_to_YYYY-MM-DD_CALL_ATMplus1
        parts = stem.split("_")
        if len(parts) < 5:
            continue
        opt_hint = parts[-2].upper()
        st_token = parts[-1].replace("PLUS", "+").replace("MINUS", "-").replace("plus", "+").replace("minus", "-")
        sub = parse_raw_rolling_json(jf, relative_offset=st_token, option_type_hint=opt_hint)
        if not sub.empty:
            frames.append(sub)
    if not frames:
        return 0, None

    merged = pd.concat(frames, ignore_index=True)
    # Deduplicate Dhan's forward-filled rolling buckets: prefer active positive-volume bar,
    # then closest relative offset to ATM (smaller |offset|).
    def _offset_rank(off: str) -> int:
        o = str(off).upper()
        if o == "ATM":
            return 0
        for sgn in ("+", "-"):
            if o.startswith(f"ATM{sgn}"):
                try:
                    return abs(int(o.split(sgn, 1)[1]))
                except ValueError:
                    return 99
        return 99

    merged["_pos_vol"] = (merged["volume"] > 0).astype("int8")
    merged["_off_rank"] = merged["relative_offset"].map(_offset_rank).astype("int8")
    merged = (
        merged.sort_values(
            ["option_type", "strike", "epoch_ts", "_pos_vol", "_off_rank", "volume"],
            ascending=[True, True, True, False, True, False],
        )
        .drop_duplicates(subset=["option_type", "strike", "epoch_ts"], keep="first")
        .drop(columns=["_pos_vol", "_off_rank"])
        .sort_values(["trade_date", "epoch_ts", "option_type", "strike"])
        .reset_index(drop=True)
    )
    out_path = month_parquet_path(
        underlying=underlying,
        expiry_flag=expiry_flag,
        expiry_code=expiry_code,
        year=year,
        month=month,
        processed_root=processed_root,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)
    return len(merged), out_path


def rebuild_all_parquets(
    *,
    underlying: str = "NIFTY",
    expiry_flag: str = "WEEK",
    expiry_code: int = 1,
    raw_root: Path = INTRADAY_RAW_ROOT,
    processed_root: Path = INTRADAY_PROCESSED_ROOT,
) -> dict[str, int]:
    base_dir = raw_root / underlying.upper() / expiry_flag.upper() / f"ec{expiry_code}" / "1m"
    stats: dict[str, int] = {}
    if not base_dir.exists():
        return stats
    for y_dir in sorted(p for p in base_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        for m_dir in sorted(p for p in y_dir.iterdir() if p.is_dir() and p.name.isdigit()):
            n, _ = rebuild_month_parquet(
                underlying=underlying,
                expiry_flag=expiry_flag,
                expiry_code=expiry_code,
                year=int(y_dir.name),
                month=int(m_dir.name),
                raw_root=raw_root,
                processed_root=processed_root,
            )
            stats[f"{y_dir.name}-{m_dir.name}"] = n
    return stats


def load_available_intraday_months(
    *,
    underlying: str = "NIFTY",
    expiry_flag: str = "WEEK",
    expiry_code: int = 1,
    processed_root: Path = INTRADAY_PROCESSED_ROOT,
) -> list[tuple[int, int, Path]]:
    base_dir = processed_root / underlying.upper() / expiry_flag.upper() / f"ec{expiry_code}"
    if not base_dir.exists():
        return []
    out: list[tuple[int, int, Path]] = []
    for y_dir in sorted(base_dir.glob("year=*")):
        yr = int(y_dir.name.split("=", 1)[1])
        for m_dir in sorted(y_dir.glob("month=*")):
            mo = int(m_dir.name.split("=", 1)[1])
            fp = m_dir / "bars.parquet"
            if fp.exists():
                out.append((yr, mo, fp))
    return out


def load_intraday_bars(
    *,
    start_date: date,
    end_date: date,
    underlying: str = "NIFTY",
    expiry_flag: str = "WEEK",
    expiry_code: int = 1,
    processed_root: Path = INTRADAY_PROCESSED_ROOT,
) -> pd.DataFrame:
    """Load deduplicated 1-minute option bars across the requested date range."""
    months = load_available_intraday_months(
        underlying=underlying,
        expiry_flag=expiry_flag,
        expiry_code=expiry_code,
        processed_root=processed_root,
    )
    s_ym = (start_date.year, start_date.month)
    e_ym = (end_date.year, end_date.month)
    # Also include 1 month prior so previous-day range/close filter works on day 1 if available
    prev_y, prev_m = (start_date.year - 1, 12) if start_date.month == 1 else (start_date.year, start_date.month - 1)
    selected = [fp for yr, mo, fp in months if (prev_y, prev_m) <= (yr, mo) <= e_ym]
    if not selected:
        return pd.DataFrame()
    frames = [pd.read_parquet(fp) for fp in selected]
    df = pd.concat(frames, ignore_index=True)
    # Keep 1 previous trading day before start_date only if needed for causal gap/range filters;
    # the engine filters trades strictly to [start_date, end_date].
    e_str = end_date.isoformat()
    df = df[df["trade_date"] <= e_str].copy()
    return df.sort_values(["trade_date", "epoch_ts", "option_type", "strike"]).reset_index(drop=True)


@dataclass
class StraddleDownloadRequest:
    start_date: date
    end_date: date
    expiry_flag: str = "WEEK"
    expiry_code: int = 1
    max_offset: int = 4
    order: str = "newest"
    requests_per_second: float = 3.0
    retry_failed: bool = False
    underlying: str = "NIFTY"


def run_straddle_download(
    req: StraddleDownloadRequest,
    base_cfg: BaseConfig,
    *,
    stop_event: threading.Event | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute a resumable DhanHQ 1-minute download with live progress snapshots."""
    manifest = IntradayManifestStore()
    manifest.seed_jobs(
        underlying=req.underlying,
        expiry_flag=req.expiry_flag,
        expiry_code=req.expiry_code,
        start_date=req.start_date,
        end_date=req.end_date,
        max_offset=req.max_offset,
    )
    if req.retry_failed:
        reset_n = manifest.reset_failed(expiry_flag=req.expiry_flag, expiry_code=req.expiry_code)
        append_log_event({"level": "INFO", "msg": f"Reset {reset_n} FAILED jobs back to PENDING."})

    pending = manifest.fetch_pending(
        expiry_flag=req.expiry_flag,
        expiry_code=req.expiry_code,
        start_date=req.start_date,
        end_date=req.end_date,
        max_offset=req.max_offset,
        order=req.order,
        retry_failed=False,
    )
    counts = manifest.summary_counts(
        expiry_flag=req.expiry_flag, expiry_code=req.expiry_code, max_offset=req.max_offset
    )
    est_seconds = len(pending) / max(req.requests_per_second, 0.2)

    if dry_run:
        return {
            "state": "DRY_RUN",
            "pending": len(pending),
            "counts": counts,
            "est_minutes": round(est_seconds / 60.0, 1),
        }

    # Clear any stale stop flag
    if STOP_FLAG_PATH.exists():
        try:
            STOP_FLAG_PATH.unlink()
        except OSError:
            pass
    PID_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE_PATH.write_text(str(os.getpid()), encoding="utf-8")

    dhan_cfg = base_cfg.dhan.model_copy(deep=True)
    dhan_cfg.requests_per_second = max(0.5, min(float(req.requests_per_second), 6.0))
    client = DhanRollingOptionsClient(dhan_cfg)

    def _save_progress(
        state: str,
        *,
        current_label: str = "",
        session_done: int = 0,
        session_failed: int = 0,
        started_ts: float = 0.0,
        last_error: str | None = None,
        months_flushed: int = 0,
    ) -> dict[str, Any]:
        elapsed = max(time.monotonic() - started_ts, 0.001) if started_ts else 0.0
        rate_per_min = (session_done / elapsed * 60.0) if (session_done > 0 and elapsed > 0) else 0.0
        c = manifest.summary_counts(
            expiry_flag=req.expiry_flag, expiry_code=req.expiry_code, max_offset=req.max_offset
        )
        eta_sec = (c["PENDING"] / (rate_per_min / 60.0)) if rate_per_min > 0 else None
        snap = {
            "state": state,
            "pid": os.getpid(),
            "updated_at": datetime.now(IST).isoformat(timespec="seconds"),
            "expiry_flag": req.expiry_flag.upper(),
            "expiry_code": req.expiry_code,
            "start_date": req.start_date.isoformat(),
            "end_date": req.end_date.isoformat(),
            "max_offset": req.max_offset,
            "order": req.order,
            "rps": dhan_cfg.requests_per_second,
            "current": current_label,
            "session_done": session_done,
            "session_failed": session_failed,
            "rate_per_min": round(rate_per_min, 1),
            "eta_seconds": round(eta_sec, 0) if eta_sec is not None else None,
            "months_flushed": months_flushed,
            "counts": c,
            "last_error": last_error,
        }
        _atomic_write_json(PROGRESS_JSON_PATH, snap)
        return snap

    t_start = time.monotonic()
    append_log_event(
        {
            "level": "INFO",
            "msg": (
                f"Download started: {req.start_date} → {req.end_date} | {req.expiry_flag} ec={req.expiry_code} "
                f"| ATM±{req.max_offset} | pending={len(pending)} | order={req.order} | rps={dhan_cfg.requests_per_second}"
            ),
        }
    )

    # Validate auth upfront before looping
    try:
        prof = client.validate_auth()
        append_log_event(
            {
                "level": "INFO",
                "msg": f"Auth OK: dataPlan={prof.dataPlan}, tokenValidity={prof.tokenValidity}",
            }
        )
    except Exception as exc:
        safe = sanitize_text(str(exc), (client.access_token, client.client_id))
        append_log_event({"level": "ERROR", "msg": f"Auth failed: {safe}"})
        snap = _save_progress("ERROR", started_ts=t_start, last_error=safe)
        try:
            PID_FILE_PATH.unlink(missing_ok=True)
        except OSError:
            pass
        return snap

    session_done = 0
    session_failed = 0
    months_flushed = 0
    dirty_months: set[tuple[int, int]] = set()
    active_ym: tuple[int, int] | None = None
    last_error: str | None = None
    final_state = "COMPLETED"

    try:
        _save_progress("RUNNING", started_ts=t_start)
        for job in pending:
            if (stop_event is not None and stop_event.is_set()) or STOP_FLAG_PATH.exists():
                final_state = "PAUSED"
                append_log_event({"level": "WARN", "msg": "Pause/Stop signal received — shutting down cleanly."})
                break

            fd = date.fromisoformat(job["from_date"])
            td = date.fromisoformat(job["to_date"])
            opt = job["option_type"]
            st = job["strike"]
            ym = (fd.year, fd.month)
            label = f"{fd.isoformat()}..{td.isoformat()} {opt} {st}"

            # Flush previous month Parquet as soon as we move to a new month!
            if active_ym is not None and ym != active_ym and active_ym in dirty_months:
                try:
                    n_rows, _ = rebuild_month_parquet(
                        underlying=req.underlying,
                        expiry_flag=req.expiry_flag,
                        expiry_code=req.expiry_code,
                        year=active_ym[0],
                        month=active_ym[1],
                    )
                    dirty_months.discard(active_ym)
                    months_flushed += 1
                    append_log_event(
                        {"level": "INFO", "msg": f"Flushed Parquet {active_ym[0]}-{active_ym[1]:02d}: {n_rows:,} rows"}
                    )
                except Exception as flush_exc:
                    append_log_event(
                        {"level": "ERROR", "msg": f"Parquet flush failed for {active_ym[0]}-{active_ym[1]:02d}: {flush_exc}"}
                    )
            active_ym = ym

            target_path = Path(job["raw_path"])
            # Reuse existing raw file on disk without overwriting!
            if target_path.exists() and target_path.stat().st_size > 10:
                df_existing = parse_raw_rolling_json(target_path, relative_offset=st, option_type_hint=opt)
                n_ex = len(df_existing)
                manifest.mark_job(
                    job["job_id"],
                    status="COMPLETED" if n_ex > 0 else "EMPTY",
                    row_count=n_ex,
                    http_status=200,
                    raw_path=str(target_path),
                )
                session_done += 1
                if n_ex > 0:
                    dirty_months.add(ym)
                if session_done % 10 == 0:
                    _save_progress(
                        "RUNNING",
                        current_label=f"(cached) {label}",
                        session_done=session_done,
                        session_failed=session_failed,
                        started_ts=t_start,
                        last_error=last_error,
                        months_flushed=months_flushed,
                    )
                continue

            try:
                res = client.fetch_rolling_options(
                    from_date=fd,
                    to_date=td,
                    strike=st,
                    option_type=opt,
                    expiry_flag=req.expiry_flag,
                    expiry_code=req.expiry_code,
                    interval_minutes=1,
                    required_data=list(ALLOWED_REQUIRED_DATA),
                    archive_path=target_path,
                    underlying_label=req.underlying,
                )
                # Ensure raw JSON was actually persisted even when client has no archive
                if not target_path.exists():
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target_path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(res["response"], separators=(",", ":")), encoding="utf-8")
                    os.replace(tmp, target_path)

                rc = int(res.get("row_count", 0))
                manifest.mark_job(
                    job["job_id"],
                    status="COMPLETED" if rc > 0 else "EMPTY",
                    row_count=rc,
                    http_status=int(res.get("http_status", 200)),
                    raw_path=str(target_path),
                )
                session_done += 1
                if rc > 0:
                    dirty_months.add(ym)
                if session_done <= 5 or session_done % 25 == 0:
                    append_log_event({"level": "OK", "msg": f"{label} -> {rc} bars"})
            except DhanAuthError as exc:
                safe = sanitize_text(str(exc), (client.access_token, client.client_id))
                manifest.mark_job(job["job_id"], status="FAILED", error_message=safe)
                session_failed += 1
                last_error = safe
                final_state = "AUTH_ERROR"
                append_log_event({"level": "ERROR", "msg": f"Auth expired/rejected — stopping: {safe}"})
                break
            except (DhanIntegrationError, Exception) as exc:
                safe = sanitize_text(str(exc), (client.access_token, client.client_id))
                manifest.mark_job(job["job_id"], status="FAILED", error_message=safe)
                session_failed += 1
                last_error = safe
                append_log_event({"level": "ERROR", "msg": f"{label} FAILED: {safe[:160]}"})

            if session_done % 5 == 0 or session_failed > 0:
                _save_progress(
                    "RUNNING",
                    current_label=label,
                    session_done=session_done,
                    session_failed=session_failed,
                    started_ts=t_start,
                    last_error=last_error,
                    months_flushed=months_flushed,
                )

        # Flush any remaining dirty months so partial runs are immediately backtestable
        for dy, dm in sorted(dirty_months):
            n_rows, _ = rebuild_month_parquet(
                underlying=req.underlying,
                expiry_flag=req.expiry_flag,
                expiry_code=req.expiry_code,
                year=dy,
                month=dm,
            )
            months_flushed += 1
            append_log_event({"level": "INFO", "msg": f"Flushed Parquet {dy}-{dm:02d}: {n_rows:,} rows"})
    finally:
        try:
            PID_FILE_PATH.unlink(missing_ok=True)
        except OSError:
            pass
        if STOP_FLAG_PATH.exists():
            try:
                STOP_FLAG_PATH.unlink(missing_ok=True)
            except OSError:
                pass

    snap = _save_progress(
        final_state,
        session_done=session_done,
        session_failed=session_failed,
        started_ts=t_start,
        last_error=last_error,
        months_flushed=months_flushed,
    )
    append_log_event(
        {
            "level": "INFO",
            "msg": f"Downloader finished with state={final_state} (session_done={session_done}, failed={session_failed})",
        }
    )
    return snap
