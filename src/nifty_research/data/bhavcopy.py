from __future__ import annotations

import hashlib
import io
import json
import logging
import time
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from nifty_research.core.calendar import MarketCalendar

logger = logging.getLogger(__name__)

UDIFF_URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
)


def parse_bhavcopy_csv(
    csv_bytes: bytes,
    *,
    underlying: str = "NIFTY",
    monthly_only: bool = True,
    calendar: MarketCalendar | None = None,
) -> pd.DataFrame:
    """Parse either NSE UDiFF (post-Jul 2024) or legacy F&O Bhavcopy CSV into normalized schema."""
    df = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    if "FinInstrmTp" in df.columns and "TckrSymb" in df.columns:
        out = _parse_udiff(df, underlying=underlying)
    elif "INSTRUMENT" in df.columns and "SYMBOL" in df.columns:
        out = _parse_legacy(df, underlying=underlying)
    else:
        raise ValueError(f"Unrecognized Bhavcopy CSV columns: {list(df.columns)[:12]}")

    if out.empty:
        return out

    if monthly_only:
        exp_series = sorted(out["expiry_date"].unique())
        monthly_expiries: set[date] = set()
        if calendar is not None:
            for exp in exp_series:
                if exp == calendar.monthly_expiry_for(exp.year, exp.month):
                    monthly_expiries.add(exp)
        else:
            by_ym: dict[tuple[int, int], list[date]] = {}
            for exp in exp_series:
                by_ym.setdefault((exp.year, exp.month), []).append(exp)
            for (_, _), exps in by_ym.items():
                monthly_expiries.add(max(exps))
        out = out.loc[out["expiry_date"].isin(monthly_expiries)].copy()

    return out.sort_values(["expiry_date", "option_type", "strike"]).reset_index(drop=True)


def _parse_udiff(df: pd.DataFrame, *, underlying: str) -> pd.DataFrame:
    sym = underlying.upper()
    sub = df.loc[(df["TckrSymb"].astype(str).str.strip() == sym) & (df["FinInstrmTp"].astype(str).str.strip() == "IDO")].copy()
    if sub.empty:
        return pd.DataFrame()

    trade_dt = pd.to_datetime(sub["TradDt"]).dt.date
    expiry_dt = pd.to_datetime(sub["XpryDt"]).dt.date
    op = pd.to_numeric(sub["OpnPric"], errors="coerce")
    hi = pd.to_numeric(sub["HghPric"], errors="coerce")
    lo = pd.to_numeric(sub["LwPric"], errors="coerce")
    cl = pd.to_numeric(sub["ClsPric"], errors="coerce")
    settle = pd.to_numeric(sub["SttlmPric"], errors="coerce")
    vol = pd.to_numeric(sub["TtlTradgVol"], errors="coerce").fillna(0.0)
    oi = pd.to_numeric(sub["OpnIntrst"], errors="coerce").fillna(0.0)
    spot = pd.to_numeric(sub["UndrlygPric"], errors="coerce")
    strike = pd.to_numeric(sub["StrkPric"], errors="coerce")
    lot_sz = pd.to_numeric(sub["NewBrdLotQty"], errors="coerce").fillna(0).astype(int)

    # Preserve raw zero-vol OHLC flags; mark price uses settle when close<=0 on illiquid days
    is_zero_vol = vol <= 0
    quality = [
        "ZERO_VOLUME_EOD" if z else ""
        for z in is_zero_vol.tolist()
    ]
    ts = pd.to_datetime(trade_dt.astype(str) + " 15:30:00")
    cal_dte = [(e - t).days for t, e in zip(trade_dt, expiry_dt)]

    return pd.DataFrame(
        {
            "timestamp": ts,
            "trade_date": trade_dt,
            "underlying": sym,
            "expiry_date": expiry_dt,
            "strike": strike.astype(float),
            "option_type": sub["OptnTp"].astype(str).str.strip().str.upper(),
            "open": op.astype(float),
            "high": hi.astype(float),
            "low": lo.astype(float),
            "close": cl.astype(float),
            "settlement_price": settle.astype(float),
            "volume": vol.astype(float),
            "oi": oi.astype(float),
            "spot": spot.astype(float),
            "vendor_iv": float("nan"),
            "lot_size_master": lot_sz,
            "source_relative_strike": "BHAVCOPY_UDIFF",
            "calendar_dte": cal_dte,
            "is_zero_volume": is_zero_vol,
            "quality_flags": quality,
        }
    )


def _parse_legacy(df: pd.DataFrame, *, underlying: str) -> pd.DataFrame:
    sym = underlying.upper()
    sub = df.loc[
        (df["SYMBOL"].astype(str).str.strip() == sym)
        & (df["INSTRUMENT"].astype(str).str.strip() == "OPTIDX")
    ].copy()
    if sub.empty:
        return pd.DataFrame()

    trade_dt = pd.to_datetime(sub["TIMESTAMP"], format="mixed").dt.date
    expiry_dt = pd.to_datetime(sub["EXPIRY_DT"], format="mixed").dt.date
    op = pd.to_numeric(sub["OPEN"], errors="coerce")
    hi = pd.to_numeric(sub["HIGH"], errors="coerce")
    lo = pd.to_numeric(sub["LOW"], errors="coerce")
    cl = pd.to_numeric(sub["CLOSE"], errors="coerce")
    settle = pd.to_numeric(sub["SETTLE_PR"], errors="coerce")
    vol = pd.to_numeric(sub["CONTRACTS"], errors="coerce").fillna(0.0)
    oi = pd.to_numeric(sub["OPEN_INT"], errors="coerce").fillna(0.0)
    strike = pd.to_numeric(sub["STRIKE_PR"], errors="coerce")

    is_zero_vol = vol <= 0
    quality = [
        "ZERO_VOLUME_EOD;LEGACY_NO_SPOT_COL" if z else "LEGACY_NO_SPOT_COL"
        for z in is_zero_vol.tolist()
    ]
    ts = pd.to_datetime(trade_dt.astype(str) + " 15:30:00")
    cal_dte = [(e - t).days for t, e in zip(trade_dt, expiry_dt)]

    return pd.DataFrame(
        {
            "timestamp": ts,
            "trade_date": trade_dt,
            "underlying": sym,
            "expiry_date": expiry_dt,
            "strike": strike.astype(float),
            "option_type": sub["OPTION_TYP"].astype(str).str.strip().str.upper(),
            "open": op.astype(float),
            "high": hi.astype(float),
            "low": lo.astype(float),
            "close": cl.astype(float),
            "settlement_price": settle.astype(float),
            "volume": vol.astype(float),
            "oi": oi.astype(float),
            "spot": float("nan"),  # Legacy Bhavcopy lacks spot; join NIFTY futures/spot separately
            "vendor_iv": float("nan"),
            "lot_size_master": 0,
            "source_relative_strike": "BHAVCOPY_LEGACY",
            "calendar_dte": cal_dte,
            "is_zero_volume": is_zero_vol,
            "quality_flags": quality,
        }
    )


def extract_zip_csv_bytes(zip_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"ZIP contains no CSV file: {zf.namelist()}")
        return zf.read(csv_names[0])


class BhavcopyIngestor:
    """Resumable downloader & normalizer for NSE UDiFF F&O Bhavcopy archives."""

    def __init__(
        self,
        *,
        calendar: MarketCalendar,
        raw_dir: str | Path = "data/raw/bhavcopy",
        processed_dir: str | Path = "data/processed/bhavcopy",
        underlying: str = "NIFTY",
        pace_seconds: float = 0.25,
        timeout_seconds: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        self.calendar = calendar
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.underlying = underlying.upper()
        self.pace_seconds = pace_seconds
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()
        self._manifest_path = self.raw_dir / "bhavcopy_manifest.json"
        self.manifest: dict[str, dict[str, Any]] = {}
        if self._manifest_path.exists():
            self.manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))

    def _save_manifest(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self._manifest_path)

    def _raw_zip_path(self, td: date) -> Path:
        ymd = td.strftime("%Y%m%d")
        return self.raw_dir / f"{td.year:04d}" / f"{td.month:02d}" / f"BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"

    def download_range(
        self,
        start_date: date,
        end_date: date,
        *,
        skip_completed: bool = True,
    ) -> dict[str, int]:
        trading_days = self.calendar.trading_days_between(start_date, end_date)
        stats = {"downloaded": 0, "not_found": 0, "skipped": 0, "failed": 0}
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept": "application/zip,*/*",
        }

        for td in trading_days:
            key = td.isoformat()
            prev = self.manifest.get(key)
            raw_path = self._raw_zip_path(td)
            if skip_completed and prev and prev.get("status") in {"DOWNLOADED", "NOT_FOUND"}:
                if prev.get("status") != "DOWNLOADED" or raw_path.exists():
                    stats["skipped"] += 1
                    continue

            if raw_path.exists():
                # Never overwrite existing raw archive
                digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
                self.manifest[key] = {
                    "status": "DOWNLOADED",
                    "raw_path": str(raw_path),
                    "sha256": digest,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                self._save_manifest()
                stats["skipped"] += 1
                continue

            url = UDIFF_URL_TEMPLATE.format(ymd=td.strftime("%Y%m%d"))
            if self.pace_seconds > 0:
                time.sleep(self.pace_seconds)
            try:
                resp = self._session.get(url, headers=headers, timeout=self.timeout_seconds)
                if resp.status_code == 404:
                    self.manifest[key] = {
                        "status": "NOT_FOUND",
                        "http_status": 404,
                        "url": url,
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    stats["not_found"] += 1
                elif resp.status_code == 200 and resp.content[:2] == b"PK":
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = raw_path.with_suffix(".zip.tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(raw_path)
                    digest = hashlib.sha256(resp.content).hexdigest()
                    self.manifest[key] = {
                        "status": "DOWNLOADED",
                        "http_status": 200,
                        "bytes": len(resp.content),
                        "raw_path": str(raw_path),
                        "sha256": digest,
                        "url": url,
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    stats["downloaded"] += 1
                else:
                    self.manifest[key] = {
                        "status": "FAILED",
                        "http_status": resp.status_code,
                        "url": url,
                        "error": f"Unexpected HTTP {resp.status_code} or non-ZIP body",
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    stats["failed"] += 1
            except Exception as exc:
                self.manifest[key] = {
                    "status": "FAILED",
                    "url": url,
                    "error": str(exc)[:400],
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                stats["failed"] += 1

            if (stats["downloaded"] + stats["not_found"] + stats["failed"]) % 20 == 0:
                self._save_manifest()

        self._save_manifest()
        return stats

    def build_normalized_parquet(
        self,
        *,
        monthly_only: bool = True,
        compression: str = "zstd",
    ) -> tuple[Path, dict[str, Any]]:
        zip_files = sorted(self.raw_dir.rglob("*.zip"))
        frames: list[pd.DataFrame] = []
        errors: list[dict[str, str]] = []
        for zp in zip_files:
            try:
                csv_bytes = extract_zip_csv_bytes(zp.read_bytes())
                part = parse_bhavcopy_csv(
                    csv_bytes,
                    underlying=self.underlying,
                    monthly_only=monthly_only,
                    calendar=self.calendar,
                )
                if not part.empty:
                    frames.append(part)
            except Exception as exc:
                errors.append({"file": str(zp), "error": str(exc)})

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.processed_dir / f"{self.underlying.lower()}_options_eod.parquet"
        if not frames:
            return out_path, {"files_parsed": len(zip_files), "rows": 0, "errors": errors}

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(["trade_date", "expiry_date", "option_type", "strike"]).reset_index(drop=True)
        # Drop exact duplicate contract-day rows deterministically
        combined = combined.drop_duplicates(subset=["trade_date", "expiry_date", "strike", "option_type"], keep="last")

        table = pa.Table.from_pandas(combined, preserve_index=False)
        pq.write_table(table, out_path, compression=compression)

        summary = {
            "files_parsed": len(zip_files),
            "rows": int(len(combined)),
            "unique_trading_days": int(combined["trade_date"].nunique()),
            "unique_expiries": int(combined["expiry_date"].nunique()),
            "date_min": str(combined["trade_date"].min()),
            "date_max": str(combined["trade_date"].max()),
            "zero_volume_rows": int(combined["is_zero_volume"].sum()),
            "output_parquet": str(out_path),
            "errors": errors,
        }
        (self.processed_dir / "bhavcopy_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return out_path, summary
