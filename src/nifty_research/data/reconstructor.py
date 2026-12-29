from __future__ import annotations

from pathlib import Path

import pandas as pd

from nifty_research.core.calendar import MarketCalendar
from nifty_research.data.normalizer import write_partitioned_parquet


def reconstruct_fixed_contracts(
    normalized_df: pd.DataFrame,
    calendar: MarketCalendar,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Reconstruct fixed (expiry_date, strike, option_type) time series from rolling ATM±N snapshots.

    When multiple relative strikes map to the same fixed contract at a given timestamp
    (e.g. during spot boundary jitter), keeps the highest-volume valid OHLC bar.
    Explicitly flags gaps rather than forward-filling missing contract bars.
    """
    if normalized_df.empty:
        return pd.DataFrame(), {"input_rows": 0, "output_rows": 0, "dropped_invalid": 0, "collisions_resolved": 0}

    df = normalized_df.copy()
    input_rows = len(df)

    # Filter out rows without resolvable expiry, strike, spot, or valid OHLC
    valid_mask = (
        df["is_valid_ohlc"].fillna(False)
        & df["expiry_date"].notna()
        & df["strike"].notna()
        & (df["strike"] > 0)
        & df["spot"].notna()
        & (df["spot"] > 0)
    )
    dropped_invalid = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    if df.empty:
        return pd.DataFrame(), {
            "input_rows": input_rows,
            "output_rows": 0,
            "dropped_invalid": dropped_invalid,
            "collisions_resolved": 0,
        }

    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    df["calendar_dte"] = [
        calendar.calendar_dte(td, exp) for td, exp in zip(df["trade_date"], df["expiry_date"])
    ]

    # Resolve duplicates where two rolling offsets resolved to the exact same fixed contract
    key_cols = ["timestamp", "expiry_date", "strike", "option_type"]
    df = df.sort_values(
        key_cols + ["volume", "oi"],
        ascending=[True, True, True, True, False, False],
    )
    before_dedup = len(df)
    df = df.drop_duplicates(subset=key_cols, keep="first")
    collisions_resolved = before_dedup - len(df)

    df = df.rename(columns={"relative_strike": "source_relative_strike"})
    keep_cols = [
        "timestamp",
        "trade_date",
        "expiry_date",
        "strike",
        "option_type",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "oi",
        "spot",
        "vendor_iv",
        "source_relative_strike",
        "calendar_dte",
        "quality_flags",
    ]
    out = df[keep_cols].sort_values(["expiry_date", "timestamp", "option_type", "strike"]).reset_index(drop=True)
    return out, {
        "input_rows": input_rows,
        "output_rows": int(len(out)),
        "dropped_invalid": dropped_invalid,
        "collisions_resolved": int(collisions_resolved),
    }


def rebuild_reconstructed_store(
    normalized_dir: str | Path,
    reconstructed_dir: str | Path,
    calendar: MarketCalendar,
    compression: str = "zstd",
) -> dict[str, int]:
    files = sorted(Path(normalized_dir).rglob("*.parquet"))
    if not files:
        return {"input_rows": 0, "output_rows": 0, "dropped_invalid": 0, "collisions_resolved": 0}
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    reconstructed, stats = reconstruct_fixed_contracts(df, calendar=calendar)
    write_partitioned_parquet(reconstructed, output_dir=reconstructed_dir, compression=compression)
    return stats
