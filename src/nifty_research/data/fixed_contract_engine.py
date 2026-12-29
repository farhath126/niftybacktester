from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.enums import OptionType
from nifty_research.data.historical_downloader import (
    DownloadManifest,
    detect_series_node,
    parse_timestamp_with_epoch,
)

_OFFSET_RE = re.compile(r"^ATM(?:([+-])(\d+))?$")


class BarClassification(str, Enum):
    VALID_TRADED_BAR = "VALID_TRADED_BAR"
    GENUINE_ZERO_VOLUME_BAR = "GENUINE_ZERO_VOLUME_BAR"
    MISSING_BAR = "MISSING_BAR"
    UNAVAILABLE_STRIKE = "UNAVAILABLE_STRIKE"
    API_FAILURE = "API_FAILURE"
    CONTRACT_NOT_YET_EXISTED = "CONTRACT_NOT_YET_EXISTED"


def parse_relative_offset(relative_strike: str) -> int | None:
    m = _OFFSET_RE.match(relative_strike.strip().upper())
    if not m:
        return None
    sign, digits = m.group(1), m.group(2)
    if not sign or not digits:
        return 0
    val = int(digits)
    return val if sign == "+" else -val


def _contract_key(underlying: str, expiry_date: date, strike: float, option_type: str) -> str:
    k_str = str(int(strike)) if float(strike).is_integer() else str(strike)
    return f"{underlying.upper()}|{expiry_date.isoformat()}|{k_str}|{option_type.upper()}"


@dataclass(frozen=True)
class ReconstructionConfig:
    underlying: str = "NIFTY"
    strike_step: int = 50
    session_open: time = time(9, 15)
    session_close: time = time(15, 29)
    interval_minutes: int = 1
    # NIFTY monthly series become active ~90 calendar days before expiry (far=ec3)
    max_listing_days_before_expiry: int = 95
    # Max allowed difference between bar-returned strike and round(spot/step)*step + offset*step
    max_strike_mapping_diff_steps: int = 1
    compression: str = "zstd"


REQUIRED_OUTPUT_COLUMNS = [
    "timestamp",
    "underlying",
    "expiry_date",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "oi",
    "iv",
    "spot",
]

AUDIT_OUTPUT_COLUMNS = [
    "timestamp_epoch",
    "timestamp_ist",
    "trade_date",
    "contract_key",
    "bar_status",
    "is_valid_ohlc",
    "is_invalid_record",
    "is_duplicate_conflict",
    "source_relative_strike",
    "source_offset_int",
    "source_expiry_code",
    "source_raw_file",
    "source_sha256",
    "source_request_params_json",
    "quality_flags",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _expected_session_timestamps(
    trade_date: date,
    cfg: ReconstructionConfig,
) -> list[datetime]:
    start_dt = datetime.combine(trade_date, cfg.session_open)
    end_dt = datetime.combine(trade_date, cfg.session_close)
    out: list[datetime] = []
    cur = start_dt
    step = timedelta(minutes=cfg.interval_minutes)
    while cur <= end_dt:
        out.append(cur)
        cur += step
    return out


class FixedContractReconstructor:
    """Reconstructs fixed (underlying, expiry_date, strike, option_type) histories from raw Dhan rolling JSONs.

    Core invariants:
    - NEVER infers a fixed strike from an ATM offset without reading the returned `strike` field.
    - NEVER uses future spot prices to determine past contract identity.
    - NEVER fabricates or forward-fills missing bars.
    - Keeps CE and PE histories completely separate.
    - Preserves source request provenance on every reconstructed bar.
    """

    def __init__(
        self,
        calendar: MarketCalendar,
        config: ReconstructionConfig | None = None,
    ) -> None:
        self.calendar = calendar
        self.config = config or ReconstructionConfig()

    def reconstruct_from_files(
        self,
        raw_files: list[Path],
        *,
        manifest_paths: list[Path] | None = None,
        contract_listing_dates: dict[str, date] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Reconstruct fixed contracts from raw JSON envelopes.

        Returns:
            contracts_df: reconstructed fixed-contract bars (required columns + provenance)
            gaps_df: classified non-bar events (MISSING_BAR, UNAVAILABLE_STRIKE, API_FAILURE, CONTRACT_NOT_YET_EXISTED)
            transitions_df: ATM-offset transitions per fixed contract over time
            report: JSON-serializable reconstruction & data-integrity report
        """
        cfg = self.config
        listing_dates = contract_listing_dates or {}

        # Load API failures from any manifests so gaps can be classified accurately
        api_failures: list[dict[str, Any]] = []
        failed_day_keys: set[tuple[date, str, str, int]] = set()
        for mp in (manifest_paths or []):
            if mp.exists():
                mf = DownloadManifest(mp)
                for e in mf.entries.values():
                    if e.status == "FAILED":
                        api_failures.append(
                            {
                                "job_id": e.job_id,
                                "from_date": e.from_date,
                                "to_date": e.to_date,
                                "option_type": e.option_type,
                                "strike": e.strike,
                                "expiry_code": e.expiry_code,
                                "error": e.error_message,
                            }
                        )
                        cur = e.from_date
                        while cur <= e.to_date:
                            opt_short = "CE" if e.option_type.upper() == "CALL" else "PE"
                            failed_day_keys.add((cur, opt_short, e.strike.upper(), e.expiry_code))
                            cur += timedelta(days=1)

        raw_rows: list[dict[str, Any]] = []
        unmapped_rows: list[dict[str, Any]] = []
        file_parse_errors: list[dict[str, str]] = []
        fetched_offsets_by_day_exp_opt: dict[tuple[date, date, str], set[int]] = {}
        spot_by_timestamp: dict[datetime, float] = {}
        mapping_diffs: list[float] = []
        mapping_exact_nearest = 0
        mapping_total = 0

        for fp in sorted(raw_files):
            if fp.name == "download_manifest.json":
                continue
            try:
                sha = _sha256_file(fp)
                envelope = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                file_parse_errors.append({"file": str(fp), "error": str(exc)})
                continue

            req = envelope.get("request", {})
            raw_body = envelope.get("response", envelope)
            opt_req = str(req.get("drvOptionType", "")).upper()
            if opt_req not in ("CALL", "PUT"):
                file_parse_errors.append({"file": str(fp), "error": f"Invalid drvOptionType: {opt_req!r}"})
                continue
            opt_short = "CE" if opt_req == "CALL" else "PE"
            expiry_flag = str(req.get("expiryFlag", "MONTH")).upper()
            expiry_code = int(req.get("expiryCode", 1))
            rel_strike = str(req.get("strike", "")).upper()
            offset_int = parse_relative_offset(rel_strike)
            req_json = json.dumps(req, sort_keys=True)

            node, series_path, detect_issues = detect_series_node(raw_body, opt_req)
            if node is None:
                file_parse_errors.append(
                    {"file": str(fp), "error": "; ".join(detect_issues) or "Unrecognized structure"}
                )
                continue

            timestamps = node.get("timestamp")
            if not isinstance(timestamps, list) or len(timestamps) == 0:
                continue

            n = len(timestamps)

            def _get_arr(key: str) -> list[Any]:
                vals = node.get(key)
                if isinstance(vals, list) and len(vals) == n:
                    return vals
                if isinstance(vals, list):
                    return list(vals[:n]) + [None] * max(0, n - len(vals))
                return [None] * n

            opens = _get_arr("open")
            highs = _get_arr("high")
            lows = _get_arr("low")
            closes = _get_arr("close")
            volumes = _get_arr("volume")
            ois = _get_arr("oi")
            ivs = _get_arr("iv")
            strikes = _get_arr("strike")
            spots = _get_arr("spot")

            for i in range(n):
                epoch_sec, ist_iso, dt_ist = parse_timestamp_with_epoch(timestamps[i])
                if dt_ist is None or epoch_sec is None:
                    unmapped_rows.append(
                        {
                            "timestamp": None,
                            "reason": BarClassification.UNAVAILABLE_STRIKE.value,
                            "detail": "Invalid/unparseable timestamp",
                            "source_raw_file": str(fp),
                            "source_relative_strike": rel_strike,
                        }
                    )
                    continue

                td = dt_ist.date()
                # Strictly past/present identity: expiry resolved ONLY from bar's trade_date + expiryCode
                expiry_date = (
                    self.calendar.resolve_expiry_for_code(td, expiry_code)
                    if expiry_flag == "MONTH"
                    else None
                )
                if expiry_date is None:
                    unmapped_rows.append(
                        {
                            "timestamp": dt_ist,
                            "reason": BarClassification.UNAVAILABLE_STRIKE.value,
                            "detail": f"Unsupported expiry_flag={expiry_flag} for fixed monthly resolution",
                            "source_raw_file": str(fp),
                            "source_relative_strike": rel_strike,
                        }
                    )
                    continue

                def _to_float(val: Any) -> float:
                    if val is None or isinstance(val, bool):
                        return float("nan")
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        return float("nan")

                actual_strike = _to_float(strikes[i])
                spot = _to_float(spots[i])
                o, h, l, c = _to_float(opens[i]), _to_float(highs[i]), _to_float(lows[i]), _to_float(closes[i])
                vol, oi = _to_float(volumes[i]), _to_float(ois[i])
                iv_raw = _to_float(ivs[i])
                iv_dec = float("nan") if math.isnan(iv_raw) else (iv_raw / 100.0 if iv_raw > 3.0 else iv_raw)

                if not math.isnan(spot) and spot > 0:
                    spot_by_timestamp.setdefault(dt_ist, spot)

                # NEVER infer fixed strike from offset! Missing/invalid strike -> unmapped.
                if math.isnan(actual_strike) or actual_strike <= 0:
                    unmapped_rows.append(
                        {
                            "timestamp": dt_ist,
                            "trade_date": td,
                            "expiry_date": expiry_date,
                            "option_type": opt_short,
                            "reason": BarClassification.UNAVAILABLE_STRIKE.value,
                            "detail": f"Returned strike field missing/invalid ({strikes[i]!r}); offset '{rel_strike}' NOT inferred",
                            "source_raw_file": str(fp),
                            "source_relative_strike": rel_strike,
                        }
                    )
                    continue

                if offset_int is not None:
                    fetched_offsets_by_day_exp_opt.setdefault((td, expiry_date, opt_short), set()).add(offset_int)

                flags: list[str] = []
                # Verify API offset-to-strike mapping empirically against bar's OWN contemporaneous spot
                if offset_int is not None and not math.isnan(spot) and spot > 0:
                    atm_nearest = round(spot / cfg.strike_step) * cfg.strike_step
                    expected_k = atm_nearest + offset_int * cfg.strike_step
                    diff_pts = actual_strike - expected_k
                    mapping_diffs.append(diff_pts)
                    mapping_total += 1
                    if abs(diff_pts) < 1e-6:
                        mapping_exact_nearest += 1
                    elif abs(diff_pts) > cfg.max_strike_mapping_diff_steps * cfg.strike_step:
                        flags.append(
                            f"INCONSISTENT_STRIKE_MAPPING(actual={actual_strike},expected≈{expected_k},diff={diff_pts:+.0f})"
                        )

                # Validate prices & OHLC invariants
                valid_ohlc = True
                if any(math.isnan(x) for x in (o, h, l, c)):
                    valid_ohlc = False
                    flags.append("MISSING_OHLC")
                elif min(o, h, l, c) < 0:
                    valid_ohlc = False
                    flags.append("NEGATIVE_PRICE")
                elif h < max(o, c) or l > min(o, c) or h < l:
                    valid_ohlc = False
                    flags.append("INVALID_OHLC_ORDER")
                elif max(o, h, l, c) > spot * 1.5 and spot > 0:
                    valid_ohlc = False
                    flags.append("IMPOSSIBLE_PRICE_GT_1.5X_SPOT")

                if math.isnan(spot) or spot <= 0:
                    flags.append("MISSING_OR_INVALID_SPOT")
                elif valid_ohlc and not math.isnan(c):
                    # Soft check: deep ITM option substantially below intrinsic value (spot vs futures basis tolerance = 1.5% spot)
                    intrinsic = max(0.0, spot - actual_strike) if opt_short == "CE" else max(0.0, actual_strike - spot)
                    if c < intrinsic - 0.015 * spot - 25.0:
                        flags.append("BELOW_SPOT_INTRINSIC_CHECK")

                if math.isnan(iv_dec) or iv_dec <= 0:
                    flags.append("MISSING_OR_INVALID_IV")

                is_zero_vol = (not math.isnan(vol)) and vol == 0.0
                if is_zero_vol:
                    bar_status = BarClassification.GENUINE_ZERO_VOLUME_BAR.value
                    flags.append("ZERO_VOLUME")
                else:
                    bar_status = BarClassification.VALID_TRADED_BAR.value

                is_invalid = (not valid_ohlc) or ("MISSING_OR_INVALID_SPOT" in flags)

                ckey = _contract_key(cfg.underlying, expiry_date, actual_strike, opt_short)
                raw_rows.append(
                    {
                        "timestamp": dt_ist,
                        "underlying": cfg.underlying.upper(),
                        "expiry_date": expiry_date,
                        "strike": float(actual_strike),
                        "option_type": opt_short,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": vol,
                        "oi": oi,
                        "iv": iv_dec,
                        "spot": spot,
                        "timestamp_epoch": epoch_sec,
                        "timestamp_ist": ist_iso,
                        "trade_date": td,
                        "contract_key": ckey,
                        "bar_status": bar_status,
                        "is_valid_ohlc": valid_ohlc,
                        "is_invalid_record": is_invalid,
                        "is_duplicate_conflict": False,
                        "source_relative_strike": rel_strike,
                        "source_offset_int": offset_int,
                        "source_expiry_code": expiry_code,
                        "source_raw_file": str(fp),
                        "source_sha256": sha,
                        "source_request_params_json": req_json,
                        "quality_flags": ";".join(flags),
                    }
                )

        if not raw_rows:
            empty_cols = REQUIRED_OUTPUT_COLUMNS + AUDIT_OUTPUT_COLUMNS
            return (
                pd.DataFrame(columns=empty_cols),
                pd.DataFrame(unmapped_rows + [{"reason": BarClassification.API_FAILURE.value, **f} for f in api_failures]),
                pd.DataFrame(columns=["contract_key", "timestamp", "from_offset", "to_offset", "spot"]),
                {
                    "total_raw_files": len(raw_files),
                    "total_reconstructed_bars": 0,
                    "unique_contracts": 0,
                    "file_parse_errors": file_parse_errors,
                    "api_failure_jobs": len(api_failures),
                    "unmapped_rows": len(unmapped_rows),
                },
            )

        all_df = pd.DataFrame(raw_rows)

        # Duplicate detection for identical (contract_key, timestamp)
        dup_mask = all_df.duplicated(subset=["contract_key", "timestamp"], keep=False)
        duplicate_rows_total = int(dup_mask.sum())
        conflicting_duplicates = 0
        dedup_indices_to_keep: list[int] = []

        # Group only duplicate keys to check OHLC agreement and record conflicts
        non_dup_df = all_df.loc[~dup_mask]
        dup_df = all_df.loc[dup_mask]
        conflict_flags_by_idx: dict[int, bool] = {}

        if not dup_df.empty:
            for (_, _), grp in dup_df.groupby(["contract_key", "timestamp"], sort=False):
                ohlc_tuples = {
                    (
                        None if math.isnan(r.open) else round(r.open, 4),
                        None if math.isnan(r.high) else round(r.high, 4),
                        None if math.isnan(r.low) else round(r.low, 4),
                        None if math.isnan(r.close) else round(r.close, 4),
                    )
                    for r in grp.itertuples(index=False)
                }
                is_conflict = len(ohlc_tuples) > 1
                if is_conflict:
                    conflicting_duplicates += 1
                # Deterministic selection: valid OHLC > highest volume > smallest |offset| > first file
                ranked = grp.assign(
                    _abs_off=grp["source_offset_int"].fillna(999).abs(),
                    _vol_sort=grp["volume"].fillna(-1.0),
                ).sort_values(
                    ["is_valid_ohlc", "_vol_sort", "_abs_off", "source_raw_file"],
                    ascending=[False, False, True, True],
                )
                chosen_idx = int(ranked.index[0])
                dedup_indices_to_keep.append(chosen_idx)
                conflict_flags_by_idx[chosen_idx] = is_conflict

        kept_dups = all_df.loc[dedup_indices_to_keep].copy() if dedup_indices_to_keep else pd.DataFrame(columns=all_df.columns)
        if not kept_dups.empty:
            for idx, is_conf in conflict_flags_by_idx.items():
                existing = kept_dups.at[idx, "quality_flags"]
                extra = "CONFLICTING_DUPLICATE_OHLC" if is_conf else "DUPLICATE_TIMESTAMP_MERGED"
                kept_dups.at[idx, "quality_flags"] = f"{existing};{extra}" if existing else extra
                kept_dups.at[idx, "is_duplicate_conflict"] = is_conf

        contracts_df = (
            pd.concat([non_dup_df, kept_dups], ignore_index=True)
            .sort_values(["contract_key", "timestamp"])
            .reset_index(drop=True)
        )
        contracts_df = contracts_df[REQUIRED_OUTPUT_COLUMNS + AUDIT_OUTPUT_COLUMNS]

        # Detect ATM-offset transitions per fixed contract over time
        transitions: list[dict[str, Any]] = []
        for ckey, grp in contracts_df.groupby("contract_key", sort=True):
            prev_off = None
            prev_ts = None
            for row in grp.itertuples(index=False):
                cur_off = row.source_relative_strike
                if prev_off is not None and cur_off != prev_off:
                    transitions.append(
                        {
                            "contract_key": ckey,
                            "expiry_date": row.expiry_date,
                            "strike": row.strike,
                            "option_type": row.option_type,
                            "timestamp": row.timestamp,
                            "prev_timestamp": prev_ts,
                            "from_offset": prev_off,
                            "to_offset": cur_off,
                            "spot": row.spot,
                        }
                    )
                prev_off = cur_off
                prev_ts = row.timestamp
        transitions_df = pd.DataFrame(transitions)

        # Classify non-bar slots strictly using contemporaneous spot & manifest failure state (NO fabrication!)
        gap_records: list[dict[str, Any]] = list(unmapped_rows)
        for fail in api_failures:
            gap_records.append(
                {
                    "timestamp": datetime.combine(fail["from_date"], cfg.session_open),
                    "trade_date": fail["from_date"],
                    "expiry_date": None,
                    "option_type": "CE" if fail["option_type"] == "CALL" else "PE",
                    "strike": None,
                    "reason": BarClassification.API_FAILURE.value,
                    "detail": f"Manifest job failed: {fail['job_id']} ({fail['error']})",
                    "source_raw_file": None,
                    "source_relative_strike": fail["strike"],
                }
            )

        observed_days = sorted(contracts_df["trade_date"].unique())
        expected_ts_by_day = {td: _expected_session_timestamps(td, cfg) for td in observed_days}

        gap_counts = {
            BarClassification.MISSING_BAR.value: 0,
            BarClassification.UNAVAILABLE_STRIKE.value: len(unmapped_rows),
            BarClassification.API_FAILURE.value: len(api_failures),
            BarClassification.CONTRACT_NOT_YET_EXISTED.value: 0,
        }

        for ckey, grp in contracts_df.groupby("contract_key", sort=True):
            expiry_dt: date = grp["expiry_date"].iloc[0]
            strike_val: float = float(grp["strike"].iloc[0])
            opt_short: str = str(grp["option_type"].iloc[0])
            exp_code: int = int(grp["source_expiry_code"].iloc[0])
            obs_ts_set = set(grp["timestamp"].tolist())
            listing_dt = listing_dates.get(
                ckey, expiry_dt - timedelta(days=cfg.max_listing_days_before_expiry)
            )

            for td in observed_days:
                if td > expiry_dt:
                    continue
                if td < listing_dt:
                    gap_counts[BarClassification.CONTRACT_NOT_YET_EXISTED.value] += len(expected_ts_by_day[td])
                    gap_records.append(
                        {
                            "timestamp": expected_ts_by_day[td][0],
                            "trade_date": td,
                            "expiry_date": expiry_dt,
                            "option_type": opt_short,
                            "strike": strike_val,
                            "reason": BarClassification.CONTRACT_NOT_YET_EXISTED.value,
                            "detail": f"Day {td} precedes listing cutoff {listing_dt} (count={len(expected_ts_by_day[td])} bars)",
                            "source_raw_file": None,
                            "source_relative_strike": None,
                        }
                    )
                    continue

                avail_offsets = fetched_offsets_by_day_exp_opt.get((td, expiry_dt, opt_short), set())
                for ts_slot in expected_ts_by_day[td]:
                    if ts_slot in obs_ts_set:
                        continue
                    spot_at_ts = spot_by_timestamp.get(ts_slot)
                    if spot_at_ts is not None and avail_offsets:
                        atm_at_ts = round(spot_at_ts / cfg.strike_step) * cfg.strike_step
                        needed_offset = int(round((strike_val - atm_at_ts) / cfg.strike_step))
                        if needed_offset not in avail_offsets:
                            rel_needed = "ATM" if needed_offset == 0 else f"ATM{needed_offset:+d}"
                            if (td, opt_short, rel_needed, exp_code) in failed_day_keys:
                                gap_counts[BarClassification.API_FAILURE.value] += 1
                            else:
                                gap_counts[BarClassification.UNAVAILABLE_STRIKE.value] += 1
                            continue
                    # Spot unknown or offset WAS fetched yet this bar wasn't present -> MISSING_BAR
                    gap_counts[BarClassification.MISSING_BAR.value] += 1

        gaps_df = pd.DataFrame(gap_records)

        # Build contract coverage summary
        contract_summaries = []
        for ckey, grp in contracts_df.groupby("contract_key", sort=True):
            offsets_seen = sorted(grp["source_relative_strike"].unique().tolist())
            n_zero_vol = int((grp["bar_status"] == BarClassification.GENUINE_ZERO_VOLUME_BAR.value).sum())
            n_invalid = int(grp["is_invalid_record"].sum())
            contract_summaries.append(
                {
                    "contract_key": ckey,
                    "underlying": str(grp["underlying"].iloc[0]),
                    "expiry_date": grp["expiry_date"].iloc[0].isoformat(),
                    "strike": float(grp["strike"].iloc[0]),
                    "option_type": str(grp["option_type"].iloc[0]),
                    "bars": int(len(grp)),
                    "trading_days": int(grp["trade_date"].nunique()),
                    "zero_volume_bars": n_zero_vol,
                    "invalid_bars": n_invalid,
                    "first_timestamp": grp["timestamp"].min().isoformat(),
                    "last_timestamp": grp["timestamp"].max().isoformat(),
                    "offsets_observed": offsets_seen,
                    "offset_switches": int((transitions_df["contract_key"] == ckey).sum()) if not transitions_df.empty else 0,
                }
            )

        diff_dist: dict[str, int] = {}
        for d in mapping_diffs:
            key = f"{int(round(d)):+d}" if not math.isnan(d) else "NaN"
            diff_dist[key] = diff_dist.get(key, 0) + 1

        # Count how many contracts have >=1 full trading day (e.g., >=300 1-min bars)
        full_day_contracts = sum(1 for cs in contract_summaries if cs["bars"] >= 300)
        ce_contracts = sum(1 for cs in contract_summaries if cs["option_type"] == "CE")
        pe_contracts = sum(1 for cs in contract_summaries if cs["option_type"] == "PE")

        report: dict[str, Any] = {
            "total_raw_files_scanned": len([f for f in raw_files if f.name != "download_manifest.json"]),
            "file_parse_errors": file_parse_errors,
            "total_reconstructed_bars": int(len(contracts_df)),
            "unique_fixed_contracts": len(contract_summaries),
            "ce_contracts": ce_contracts,
            "pe_contracts": pe_contracts,
            "contracts_with_ge_300_bars": full_day_contracts,
            "trading_days_covered": [d.isoformat() for d in observed_days],
            "expiries_reconstructed": sorted({cs["expiry_date"] for cs in contract_summaries}),
            "offset_to_strike_verification": {
                "bars_checked": mapping_total,
                "exact_nearest_50_match": mapping_exact_nearest,
                "exact_match_pct": round(mapping_exact_nearest / mapping_total * 100.0, 2) if mapping_total else 0.0,
                "actual_minus_expected_diff_pts_histogram": dict(sorted(diff_dist.items())),
            },
            "bar_status_counts": {
                BarClassification.VALID_TRADED_BAR.value: int(
                    (contracts_df["bar_status"] == BarClassification.VALID_TRADED_BAR.value).sum()
                ),
                BarClassification.GENUINE_ZERO_VOLUME_BAR.value: int(
                    (contracts_df["bar_status"] == BarClassification.GENUINE_ZERO_VOLUME_BAR.value).sum()
                ),
                **gap_counts,
            },
            "anomalies": {
                "duplicate_rows_seen": duplicate_rows_total,
                "conflicting_duplicate_ohlc_groups": conflicting_duplicates,
                "invalid_ohlc_or_price_bars": int(contracts_df["is_invalid_record"].sum()),
                "inconsistent_strike_mapping_bars": int(
                    contracts_df["quality_flags"].str.contains("INCONSISTENT_STRIKE_MAPPING", na=False).sum()
                ),
                "atm_offset_transitions_count": int(len(transitions_df)),
            },
            "contracts": contract_summaries,
        }
        return contracts_df, gaps_df, transitions_df, report

    def write_outputs(
        self,
        contracts_df: pd.DataFrame,
        gaps_df: pd.DataFrame,
        transitions_df: pd.DataFrame,
        report: dict[str, Any],
        output_dir: str | Path,
    ) -> Path:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if not contracts_df.empty:
            table = pa.Table.from_pandas(contracts_df, preserve_index=False)
            pq.write_table(table, out_dir / "fixed_contracts.parquet", compression=self.config.compression)
        if not gaps_df.empty:
            gaps_df.to_csv(out_dir / "gaps_and_unmapped.csv", index=False)
        if not transitions_df.empty:
            transitions_df.to_csv(out_dir / "offset_transitions.csv", index=False)

        (out_dir / "reconstruction_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

        ov = report["offset_to_strike_verification"]
        bs = report["bar_status_counts"]
        an = report["anomalies"]
        lines = [
            "# Fixed-Contract Reconstruction Report",
            "",
            f"- **Raw files scanned:** {report['total_raw_files_scanned']}",
            f"- **Total reconstructed bars:** {report['total_reconstructed_bars']:,}",
            f"- **Unique fixed-strike contracts:** {report['unique_fixed_contracts']} "
            f"(CE: {report['ce_contracts']}, PE: {report['pe_contracts']})",
            f"- **Contracts with ≥300 1-min bars (~full day):** {report['contracts_with_ge_300_bars']}",
            f"- **Expiries reconstructed:** `{report['expiries_reconstructed']}`",
            f"- **Trading days covered:** `{report['trading_days_covered']}`",
            "",
            "## API Offset → Actual Strike Verification",
            f"- **Bars checked:** {ov['bars_checked']:,}",
            f"- **Exact `round(spot/50)*50 + offset*50` match:** {ov['exact_nearest_50_match']:,} ({ov['exact_match_pct']:.2f}%)",
            f"- **Difference histogram (actual − expected pts):** `{ov['actual_minus_expected_diff_pts_histogram']}`",
            "",
            "## Bar & Gap Classification (no fabricated prices)",
        ]
        for k, v in bs.items():
            lines.append(f"- `{k}`: {v:,}")

        lines.extend(
            [
                "",
                "## Anomalies Detected",
                f"- Duplicate rows seen across/within offsets: {an['duplicate_rows_seen']:,}",
                f"- Conflicting duplicate OHLC groups: {an['conflicting_duplicate_ohlc_groups']:,}",
                f"- Invalid OHLC / impossible price bars (flagged, preserved): {an['invalid_ohlc_or_price_bars']:,}",
                f"- Inconsistent strike mapping bars: {an['inconsistent_strike_mapping_bars']:,}",
                f"- ATM-offset transitions detected: {an['atm_offset_transitions_count']:,}",
                "",
                "## Reconstructed Fixed-Strike Contracts",
                "| Contract Key | Bars | Zero-Vol | Invalid | Offsets Observed | Switches |",
                "| :--- | ---: | ---: | ---: | :--- | ---: |",
            ]
        )
        for cs in report["contracts"]:
            lines.append(
                f"| `{cs['contract_key']}` | {cs['bars']} | {cs['zero_volume_bars']} | "
                f"{cs['invalid_bars']} | `{', '.join(cs['offsets_observed'])}` | {cs['offset_switches']} |"
            )

        (out_dir / "reconstruction_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_dir
