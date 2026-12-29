from __future__ import annotations

import logging
import os
import random
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from nifty_research.core.config import DhanConfig
from nifty_research.data.dhan_archive import RawResponseArchive
from nifty_research.data.dhan_schemas import (
    AUTH_ERROR_CODES,
    DhanErrorPayload,
    DhanProfileResponse,
    RollingOptionsRequest,
    RollingOptionsResponse,
    mask_client_id,
    sanitize_text,
)

logger = logging.getLogger(__name__)


class DhanIntegrationError(RuntimeError):
    """Base error for DhanHQ integration layer."""


class DhanHTTPError(DhanIntegrationError):
    """Raised on non-2xx HTTP responses without structured Dhan error payloads."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class DhanRateLimitError(DhanHTTPError):
    """Transient HTTP 429 or 5xx response eligible for exponential backoff retry."""


class DhanAPIError(DhanIntegrationError):
    """Raised on structured DhanHQ API error responses (e.g., DH-901, DH-905, 807-810)."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.error_type = error_type
        self.error_message = error_message
        super().__init__(
            f"Dhan API error (HTTP {status_code}, code={error_code}, type={error_type}): {error_message}"
        )


class DhanAuthError(DhanAPIError):
    """Raised when access token or client ID is missing, invalid, or expired."""


class DhanValidationError(DhanIntegrationError):
    """Raised when a DhanHQ response fails schema validation."""


class _RateLimiter:
    """Thread-safe serial pacing limiter to prevent burst/parallel abuse."""

    def __init__(self, requests_per_second: float) -> None:
        self._min_interval = 1.0 / max(requests_per_second, 0.1)
        self._lock = threading.Lock()
        self._last_ts = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_ts
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_ts = time.monotonic()


def split_date_range_chunks(
    from_date: date,
    to_date: date,
    max_days: int = 30,
) -> list[tuple[date, date]]:
    """Split [from_date, to_date] into inclusive calendar-day chunks <= max_days."""
    if to_date < from_date:
        raise ValueError(f"to_date ({to_date}) must be >= from_date ({from_date})")
    if max_days < 1 or max_days > 30:
        raise ValueError(f"max_days must be in [1, 30], got {max_days}")
    chunks: list[tuple[date, date]] = []
    cur = from_date
    while cur <= to_date:
        chunk_end = min(cur + timedelta(days=max_days - 1), to_date)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


class DhanRollingOptionsClient:
    """Read-only DhanHQ v2 client for authentication checks and expired rolling options.

    Security guarantees:
    - Reads DHAN_ACCESS_TOKEN and DHAN_CLIENT_ID from environment / local .env only.
    - Never logs tokens, headers, or unmasked client IDs.
    - Persists every raw JSON response to disk before schema validation/transformation.
    - Intentionally implements NO live order placement / trading endpoints.
    """

    DEFAULT_REQUIRED_DATA = [
        "open",
        "high",
        "low",
        "close",
        "iv",
        "volume",
        "strike",
        "oi",
        "spot",
    ]

    def __init__(
        self,
        config: DhanConfig,
        *,
        access_token: str | None = None,
        client_id: str | None = None,
        session: requests.Session | None = None,
        archive: RawResponseArchive | None = None,
        max_backoff_seconds: float = 30.0,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.config = config
        self.access_token = (access_token if access_token is not None else os.getenv("DHAN_ACCESS_TOKEN", "")).strip()
        self.client_id = (client_id if client_id is not None else os.getenv("DHAN_CLIENT_ID", "")).strip()
        if not self.access_token:
            raise DhanAuthError(
                status_code=0,
                error_code="MISSING_TOKEN",
                error_type="Configuration_Error",
                error_message="DHAN_ACCESS_TOKEN is not set. Add it to your local .env file (never commit or paste in chat).",
            )
        self._session = session or requests.Session()
        self._limiter = _RateLimiter(config.requests_per_second)
        self._archive = archive
        self._max_backoff_seconds = max_backoff_seconds
        self._sleep = sleep_fn

    def _secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.access_token, self.client_id) if s)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "access-token": self.access_token,
        }
        if self.client_id:
            headers["client-id"] = self.client_id
        return headers

    def _request_with_retry(
        self,
        method: str,
        endpoint: str,
        *,
        json_payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any, float]:
        url = f"{self.config.base_url.rstrip('/')}{endpoint}"
        max_attempts = max(1, int(self.config.max_retries))
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            self._limiter.wait()
            t0 = time.monotonic()
            try:
                resp = self._session.request(
                    method=method.upper(),
                    url=url,
                    headers=self._headers(),
                    json=json_payload,
                    timeout=self.config.timeout_seconds,
                )
                duration_ms = (time.monotonic() - t0) * 1000.0
                safe_params = json_payload if json_payload is not None else {}
                logger.info(
                    "dhan_request method=%s endpoint=%s client=%s attempt=%d/%d status=%d duration_ms=%.1f params=%s",
                    method.upper(),
                    endpoint,
                    mask_client_id(self.client_id),
                    attempt,
                    max_attempts,
                    resp.status_code,
                    duration_ms,
                    safe_params,
                )

                try:
                    parsed_body = resp.json()
                except ValueError as json_exc:
                    if resp.status_code == 429 or resp.status_code >= 500:
                        raise DhanRateLimitError(resp.status_code, "Non-JSON transient error body") from json_exc
                    raise DhanHTTPError(
                        resp.status_code,
                        sanitize_text(resp.text[:300], self._secrets()),
                    ) from json_exc

                if resp.status_code == 429 or resp.status_code >= 500:
                    err_payload = DhanErrorPayload.from_body(parsed_body)
                    detail = (
                        f"{err_payload.errorCode}: {err_payload.errorMessage}"
                        if err_payload
                        else sanitize_text(str(parsed_body)[:300], self._secrets())
                    )
                    raise DhanRateLimitError(resp.status_code, detail)

                if resp.status_code in (401, 403):
                    err = DhanErrorPayload.from_body(parsed_body)
                    raise DhanAuthError(
                        status_code=resp.status_code,
                        error_code=err.errorCode if err else None,
                        error_type=err.errorType if err else "HTTP_Auth_Error",
                        error_message=sanitize_text(
                            (err.errorMessage if err else str(parsed_body)[:300]) or "",
                            self._secrets(),
                        ),
                    )

                if resp.status_code >= 400:
                    err = DhanErrorPayload.from_body(parsed_body)
                    if err is not None:
                        cls = DhanAuthError if (err.errorCode in AUTH_ERROR_CODES) else DhanAPIError
                        raise cls(
                            status_code=resp.status_code,
                            error_code=err.errorCode,
                            error_type=err.errorType,
                            error_message=sanitize_text(err.errorMessage or "", self._secrets()),
                        )
                    raise DhanHTTPError(
                        resp.status_code,
                        sanitize_text(str(parsed_body)[:300], self._secrets()),
                    )

                # Some Dhan endpoints return HTTP 200 with structured failure payload
                api_err = DhanErrorPayload.from_body(parsed_body)
                if api_err is not None:
                    cls = DhanAuthError if (api_err.errorCode in AUTH_ERROR_CODES) else DhanAPIError
                    raise cls(
                        status_code=resp.status_code,
                        error_code=api_err.errorCode,
                        error_type=api_err.errorType,
                        error_message=sanitize_text(api_err.errorMessage or "", self._secrets()),
                    )

                return resp.status_code, parsed_body, duration_ms

            except (DhanRateLimitError, requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                duration_ms = (time.monotonic() - t0) * 1000.0
                safe_msg = sanitize_text(str(exc), self._secrets())
                if attempt >= max_attempts:
                    logger.error(
                        "dhan_request_exhausted method=%s endpoint=%s attempt=%d/%d duration_ms=%.1f error=%s",
                        method.upper(),
                        endpoint,
                        attempt,
                        max_attempts,
                        duration_ms,
                        safe_msg,
                    )
                    raise
                backoff = min(self._max_backoff_seconds, (2 ** (attempt - 1)) * 1.0)
                jitter = random.uniform(0.0, 0.25 * backoff)
                delay = backoff + jitter
                logger.warning(
                    "dhan_request_retry method=%s endpoint=%s attempt=%d/%d sleep_s=%.2f error=%s",
                    method.upper(),
                    endpoint,
                    attempt,
                    max_attempts,
                    delay,
                    safe_msg,
                )
                self._sleep(delay)

        assert last_exc is not None
        raise last_exc

    def validate_auth(self) -> DhanProfileResponse:
        """Validate access token & Data API subscription via GET /v2/profile."""
        status_code, body, _ = self._request_with_retry("GET", "/profile")
        if not isinstance(body, dict):
            raise DhanValidationError(f"Expected JSON object from /profile, got {type(body).__name__}")
        try:
            profile = DhanProfileResponse.model_validate(body)
        except Exception as exc:
            raise DhanValidationError(
                f"Invalid /profile response schema (HTTP {status_code}): {exc}"
            ) from exc
        if self.client_id and profile.dhanClientId != self.client_id:
            logger.warning(
                "dhan_client_id_mismatch env_client=%s profile_client=%s",
                mask_client_id(self.client_id),
                mask_client_id(profile.dhanClientId),
            )
        return profile

    def fetch_rolling_options(
        self,
        *,
        from_date: date,
        to_date: date,
        strike: str,
        option_type: str,
        expiry_flag: str = "MONTH",
        expiry_code: int = 1,
        interval_minutes: int | None = None,
        security_id: str | None = None,
        required_data: list[str] | None = None,
        archive_path: Path | None = None,
        underlying_label: str = "NIFTY",
    ) -> dict[str, Any]:
        """Fetch, archive raw JSON, and validate one rollingoption request (<=30 calendar days)."""
        interval = interval_minutes if interval_minutes is not None else self.config.default_interval_minutes
        req = RollingOptionsRequest(
            exchangeSegment=self.config.underlying_segment,
            interval=interval,
            securityId=str(security_id or self.config.underlying_security_id),
            instrument=self.config.underlying_instrument,
            expiryFlag=expiry_flag.upper(),  # type: ignore[arg-type]
            expiryCode=int(expiry_code),
            strike=strike,
            drvOptionType=option_type.upper(),  # type: ignore[arg-type]
            requiredData=list(required_data or self.DEFAULT_REQUIRED_DATA),
            fromDate=from_date,
            toDate=to_date,
        )
        payload = req.to_api_payload()
        endpoint = self.config.rolling_endpoint

        status_code, body, duration_ms = self._request_with_retry(
            "POST", endpoint, json_payload=payload
        )

        # Save raw JSON response to disk BEFORE validating/transforming
        saved_path: str | None = None
        sha256_digest: str | None = None
        if self._archive is not None:
            target = archive_path or self._archive.build_path(
                underlying=underlying_label,
                expiry_flag=req.expiryFlag,
                expiry_code=req.expiryCode,
                interval_minutes=req.interval,
                option_type=req.drvOptionType,
                strike=req.strike,
                from_date=req.fromDate,
                to_date=req.toDate,
            )
            saved, sha256_digest = self._archive.save(
                path=target,
                endpoint=endpoint,
                request_payload=payload,
                http_status=status_code,
                duration_ms=duration_ms,
                raw_response=body,
            )
            saved_path = str(saved)

        if not isinstance(body, dict):
            raise DhanValidationError(
                f"Expected JSON object from {endpoint}, got {type(body).__name__}"
            )
        try:
            validated = RollingOptionsResponse.model_validate(body)
            series = validated.extract_series(req.drvOptionType)
        except Exception as exc:
            raise DhanValidationError(
                f"Rolling options response failed validation (archived={saved_path}): {exc}"
            ) from exc

        missing_fields = series.validate_requested_fields(req.requiredData)
        if missing_fields:
            logger.warning(
                "dhan_missing_requested_fields strike=%s option_type=%s expiry_code=%d missing=%s",
                req.strike,
                req.drvOptionType,
                req.expiryCode,
                missing_fields,
            )

        return {
            "request": payload,
            "response": body,
            "http_status": status_code,
            "duration_ms": round(duration_ms, 2),
            "row_count": len(series.timestamp),
            "missing_requested_fields": missing_fields,
            "raw_path": saved_path,
            "sha256": sha256_digest,
        }
