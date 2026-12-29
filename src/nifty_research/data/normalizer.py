from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.enums import OptionType

IST = ZoneInfo("Asia/Kolkata")


def _extract_series_node(envelope: dict[str, Any], option_type: OptionType) -> dict[str, Any] | None:
    resp = envelope.get("response", envelope)
    data = resp.get("data", resp)
    if not isinstance(data, dict):
        return None
    leg_key = "ce" if option_type == OptionType.CE else "pe"
    if isinstance(data.get(leg_key), dict):
        return data[leg_key]
    if "timestamp" in data:
        return data
    return None


def _parse_dhan_timestamp(ts_value: Any) -> datetime:
    if isinstance(ts_value, (int, float)):
        # Handle epoch seconds vs milliseconds
        sec = ts_value / 1000.0 if ts_value > 1e12 else float(ts_value)
        return datetime.fromtimestamp(sec, tz=timezone.utc).astimezone(IST).replace(tzinfo=None)
    if isinstance(ts_value, str):
        dt = datetime.fromisoformat(ts_value.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            return dt.astimezone(IST).replace(tzinfo=None)
        return dt
    raise ValueError(f"Unsupported timestamp value: {ts_value!r}")


def normalize_raw_payload(
    envelope: dict[str, Any],
    calendar: MarketCalendar,
    underlying: str = "NIFTY",
) -> pd.DataFrame:
    """Normalize a single DhanHQ rollingoption JSON envelope into a validated DataFrame."""
    req = envelope.get("request", {})
    opt_raw = str(req.get("drvOptionType", "CALL"))
    opt_type = OptionType.from_dhan(opt_raw)
    expiry_flag = str(req.get("expiryFlag", "MONTH")).upper()
    expiry_code = int(req.get("expiryCode", 1))
    rel_strike = str(req.get("strike", "ATM")).upper()

    node = _extract_series_node(envelope, opt_type)
    if not node:
        return pd.DataFrame()

    timestamps = node.get("timestamp") or []
    n = len(timestamps)
    if n == 0:
        return pd.DataFrame()

    def _arr(key: str, default: Any = None) -> list[Any]:
        vals = node.get(key)
        if isinstance(vals, list) and len(vals) == n:
            return vals
        return [default] * n

    opens = _arr("open", 0.0)
    highs = _arr("high", 0.0)
    lows = _arr("low", 0.0)
    closes = _arr("close", 0.0)
    volumes = _arr("volume", 0.0)
    ois = _arr("oi", 0.0)
    ivs = _arr("iv", None)
    strikes = _arr("strike", None)
    spots = _arr("spot", None)

    rows = []
    for i in range(n):
        ts = _parse_dhan_timestamp(timestamps[i])
        td = ts.date()
        expiry_dt = calendar.resolve_expiry_for_code(td, expiry_code) if expiry_flag == "MONTH" else None
        o = float(opens[i]) if opens[i] is not None else float("nan")
        h = float(highs[i]) if highs[i] is not None else float("nan")
        l = float(lows[i]) if lows[i] is not None else float("nan")
        c = float(closes[i]) if closes[i] is not None else float("nan")
        v = float(volumes[i]) if volumes[i] is not None else 0.0
        oi = float(ois[i]) if ois[i] is not None else 0.0
        iv_raw = float(ivs[i]) if ivs[i] is not None else None
        # Dhan IV may arrive as percentage (e.g., 14.5) or decimal (0.145); normalize > 3.0 as pct
        vendor_iv = (iv_raw / 100.0) if (iv_raw is not None and iv_raw > 3.0) else iv_raw
        strike = float(strikes[i]) if strikes[i] is not None else float("nan")
        spot = float(spots[i]) if spots[i] is not None else float("nan")

        flags: list[str] = []
        valid_ohlc = True
        if any(pd.isna(x) for x in (o, h, l, c)) or min(o, h, l, c) < 0:
            valid_ohlc = False
            flags.append("INVALID_OHLC_NAN_OR_NEG")
        elif h < max(o, c) or l > min(o, c) or h < l:
            valid_ohlc = False
            flags.append("INVALID_OHLC_ORDER")
        if pd.isna(spot) or spot <= 0:
            flags.append("MISSING_SPOT")
        if pd.isna(strike) or strike <= 0:
            flags.append("MISSING_STRIKE")
        if vendor_iv is None or pd.isna(vendor_iv) or vendor_iv <= 0:
            flags.append("MISSING_IV")
        is_stale = v <= 0 or (valid_ohlc and o == h == l == c)
        if is_stale:
            flags.append("ZERO_VOL_OR_FLAT")

        rows.append(
            {
                "timestamp": ts,
                "trade_date": td,
                "underlying": underlying,
                "expiry_flag": expiry_flag,
                "expiry_code": expiry_code,
                "expiry_date": expiry_dt,
                "relative_strike": rel_strike,
                "strike": strike,
                "option_type": opt_type.value,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "oi": oi,
                "vendor_iv": vendor_iv,
                "spot": spot,
                "is_valid_ohlc": valid_ohlc,
                "is_stale": is_stale,
                "quality_flags": ";".join(flags),
            }
        )

    return pd.DataFrame(rows)


def normalize_raw_directory(
    raw_dir: str | Path,
    output_dir: str | Path,
    calendar: MarketCalendar,
    underlying: str = "NIFTY",
    compression: str = "zstd",
) -> dict[str, int]:
    """Normalize all raw JSON envelopes in raw_dir into year/month-partitioned Parquet."""
    raw_path = Path(raw_dir)
    files = sorted(raw_path.rglob("*.json"))
    frames: list[pd.DataFrame] = []
    for fp in files:
        envelope = json.loads(fp.read_text(encoding="utf-8"))
        df = normalize_raw_payload(envelope, calendar=calendar, underlying=underlying)
        if not df.empty:
            frames.append(df)

    if not frames:
        return {"total_rows": 0, "invalid_ohlc_rows": 0, "stale_rows": 0, "duplicate_rows": 0, "missing_spot_rows": 0, "missing_iv_rows": 0}

    combined = pd.concat(frames, ignore_index=True)
    dedup_cols = ["timestamp", "expiry_flag", "expiry_code", "relative_strike", "option_type"]
    before = len(combined)
    combined = combined.sort_values(dedup_cols).drop_duplicates(subset=dedup_cols, keep="last")
    dup_count = before - len(combined)

    write_partitioned_parquet(combined, output_dir=output_dir, compression=compression)

    return {
        "total_rows": int(len(combined)),
        "invalid_ohlc_rows": int((~combined["is_valid_ohlc"]).sum()),
        "stale_rows": int(combined["is_stale"].sum()),
        "duplicate_rows": int(dup_count),
        "missing_spot_rows": int((combined["spot"].isna() | (combined["spot"] <= 0)).sum()),
        "missing_iv_rows": int(combined["vendor_iv"].isna().sum()),
    }


def write_partitioned_parquet(
    df: pd.DataFrame,
    output_dir: str | Path,
    date_col: str = "trade_date",
    compression: str = "zstd",
) -> list[Path]:
    """Write DataFrame as year=YYYY/month=MM/part.parquet for fast, M1-friendly DuckDB scans."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return []

    work = df.copy()
    dt_series = pd.to_datetime(work[date_col])
    work["_year"] = dt_series.dt.year
    work["_month"] = dt_series.dt.month

    written: list[Path] = []
    for (year, month), grp in work.groupby(["_year", "_month"], sort=True):
        part_dir = out_root / f"year={int(year):04d}" / f"month={int(month):02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        out_file = part_dir / "data.parquet"
        clean = grp.drop(columns=["_year", "_month"])
        table = pa.Table.from_pandas(clean, preserve_index=False)
        pq.write_table(table, out_file, compression=compression)
        written.append(out_file)
    return written
