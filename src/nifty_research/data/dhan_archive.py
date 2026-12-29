from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any


class RawResponseArchive:
    """Immutable, atomic raw JSON archive for DhanHQ API responses (never stores secrets)."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def build_path(
        self,
        *,
        underlying: str,
        expiry_flag: str,
        expiry_code: int,
        interval_minutes: int,
        option_type: str,
        strike: str,
        from_date: date,
        to_date: date,
    ) -> Path:
        safe_strike = strike.upper().replace("+", "plus").replace("-", "minus")
        span = (
            from_date.isoformat()
            if from_date == to_date
            else f"{from_date.isoformat()}_to_{to_date.isoformat()}"
        )
        return (
            self.root_dir
            / underlying.upper()
            / expiry_flag.upper()
            / f"ec{expiry_code}"
            / f"{interval_minutes}m"
            / f"{from_date.year:04d}"
            / f"{from_date.month:02d}"
            / f"{span}_{option_type.upper()}_{safe_strike}.json"
        )

    def save(
        self,
        *,
        path: Path,
        endpoint: str,
        request_payload: dict[str, Any],
        http_status: int,
        duration_ms: float,
        raw_response: Any,
    ) -> tuple[Path, str]:
        """Atomically persist raw JSON envelope *before* any schema transform."""
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "endpoint": endpoint,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "http_status": int(http_status),
            "duration_ms": round(float(duration_ms), 2),
            "request": request_payload,
            "response": raw_response,
        }
        encoded = json.dumps(envelope, indent=2, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_bytes(encoded)
        tmp_path.replace(path)
        return path, digest
