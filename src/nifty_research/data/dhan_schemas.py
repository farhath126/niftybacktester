from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ALLOWED_INTERVALS = (1, 5, 15, 25, 60)
ALLOWED_REQUIRED_DATA = (
    "open",
    "high",
    "low",
    "close",
    "iv",
    "volume",
    "strike",
    "oi",
    "spot",
)
STRIKE_PATTERN = re.compile(r"^ATM(?:[+-][1-9]\d?)?$")
_JWT_PATTERN = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")

AUTH_ERROR_CODES = {"DH-901", "807", "808", "809", "810"}


def redact_secret(value: str | None) -> str:
    """Redact credentials completely for safe logging/archiving."""
    if not value:
        return "[NOT_SET]"
    return "[REDACTED]"


def mask_client_id(value: str | None) -> str:
    """Mask client ID, exposing at most the last 3 characters for debugging."""
    if not value:
        return "[NOT_SET]"
    if len(value) <= 3:
        return "[REDACTED]"
    return f"***{value[-3:]}"


def sanitize_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Strip any JWTs or explicit secret strings from log/error text."""
    out = _JWT_PATTERN.sub("[REDACTED_JWT]", text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    return out


class RollingOptionsRequest(BaseModel):
    """Strict request schema for POST https://api.dhan.co/v2/charts/rollingoption."""

    model_config = ConfigDict(extra="forbid")

    exchangeSegment: str = "NSE_FNO"
    interval: int = 1
    securityId: str = "13"
    instrument: str = "OPTIDX"
    expiryFlag: Literal["WEEK", "MONTH"] = "MONTH"
    expiryCode: int = 1
    strike: str = "ATM"
    drvOptionType: Literal["CALL", "PUT"] = "CALL"
    requiredData: list[str] = Field(default_factory=lambda: list(ALLOWED_REQUIRED_DATA))
    fromDate: date
    toDate: date

    @field_validator("interval", mode="before")
    @classmethod
    def _coerce_interval(cls, v: Any) -> int:
        iv = int(v)
        if iv not in ALLOWED_INTERVALS:
            raise ValueError(f"interval must be one of {ALLOWED_INTERVALS}, got {iv}")
        return iv

    @field_validator("expiryCode")
    @classmethod
    def _check_expiry_code(cls, v: int) -> int:
        # Verified live on DhanHQ v2: expiryCode=0 returns HTTP 400 DH-905 "expiryCode is required".
        if v not in (1, 2, 3):
            raise ValueError(f"expiryCode must be in (1, 2, 3), got {v}")
        return v

    @field_validator("strike")
    @classmethod
    def _check_strike(cls, v: str) -> str:
        s = v.strip().upper()
        if not STRIKE_PATTERN.match(s):
            raise ValueError(
                f"Invalid strike offset {v!r}; expected 'ATM' or 'ATM+N'/'ATM-N'"
            )
        return s

    @field_validator("requiredData")
    @classmethod
    def _check_required_data(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("requiredData must not be empty")
        invalid = [item for item in v if item not in ALLOWED_REQUIRED_DATA]
        if invalid:
            raise ValueError(
                f"Unsupported requiredData fields {invalid}; allowed={ALLOWED_REQUIRED_DATA}"
            )
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def _check_date_range(self) -> "RollingOptionsRequest":
        if self.toDate < self.fromDate:
            raise ValueError(
                f"toDate ({self.toDate}) must be >= fromDate ({self.fromDate})"
            )
        inclusive_days = (self.toDate - self.fromDate).days + 1
        # Verified live on DhanHQ v2: (toDate - fromDate) > 1 day returns HTTP 400 DH-905.
        if inclusive_days > 2:
            raise ValueError(
                f"Date range spans {inclusive_days} inclusive calendar days; "
                "live DhanHQ /v2/charts/rollingoption accepts at most 2 inclusive days "
                "(toDate - fromDate <= 1) per request"
            )
        return self

    def to_api_payload(self) -> dict[str, Any]:
        return {
            "exchangeSegment": self.exchangeSegment,
            "interval": self.interval,
            "securityId": self.securityId,
            "instrument": self.instrument,
            "expiryFlag": self.expiryFlag,
            "expiryCode": self.expiryCode,
            "strike": self.strike,
            "drvOptionType": self.drvOptionType,
            "requiredData": self.requiredData,
            "fromDate": self.fromDate.isoformat(),
            "toDate": self.toDate.isoformat(),
        }


class DhanErrorPayload(BaseModel):
    """Structured DhanHQ error response (handles both top-level and nested Data API errors)."""

    model_config = ConfigDict(extra="allow")

    errorCode: str | None = None
    errorType: str | None = None
    errorMessage: str | None = None

    @classmethod
    def from_body(cls, body: Any) -> "DhanErrorPayload | None":
        if not isinstance(body, dict):
            return None
        if any(k in body for k in ("errorCode", "errorType", "errorMessage")):
            return cls(
                errorCode=str(body.get("errorCode")) if body.get("errorCode") is not None else None,
                errorType=str(body.get("errorType")) if body.get("errorType") is not None else None,
                errorMessage=str(body.get("errorMessage")) if body.get("errorMessage") is not None else None,
            )
        # Dhan Data APIs occasionally return {"status": "failure", "data": {"807": "msg"}}
        data = body.get("data")
        if body.get("status") in {"failure", "error"} or (isinstance(data, dict) and data and all(str(k).isdigit() for k in data.keys())):
            if isinstance(data, dict) and data:
                code, msg = next(iter(data.items()))
                return cls(errorCode=str(code), errorType="Data_API_Error", errorMessage=str(msg))
            remarks = body.get("remarks")
            if isinstance(remarks, dict):
                return cls(
                    errorCode=str(remarks.get("error_code")) if remarks.get("error_code") is not None else None,
                    errorType=str(remarks.get("error_type")) if remarks.get("error_type") is not None else None,
                    errorMessage=str(remarks.get("error_message")) if remarks.get("error_message") is not None else None,
                )
            return cls(
                errorCode=None,
                errorType="API_Failure",
                errorMessage=str(remarks or body.get("message") or "Unknown Dhan API error"),
            )
        return None


class DhanProfileResponse(BaseModel):
    """Response schema for GET https://api.dhan.co/v2/profile."""

    model_config = ConfigDict(extra="allow")

    dhanClientId: str
    tokenValidity: str | None = None
    activeSegment: str | None = None
    ddpi: str | None = None
    mtf: str | None = None
    dataPlan: str | None = None
    dataValidity: str | None = None

    def redacted_summary(self) -> dict[str, Any]:
        return {
            "dhanClientId": mask_client_id(self.dhanClientId),
            "tokenValidity": self.tokenValidity,
            "activeSegment": self.activeSegment,
            "ddpi": self.ddpi,
            "mtf": self.mtf,
            "dataPlan": self.dataPlan,
            "dataValidity": self.dataValidity,
        }


class RollingOptionsSeries(BaseModel):
    """Validated OHLC/IV/OI/strike/spot time-series arrays returned for one option leg."""

    model_config = ConfigDict(extra="allow")

    timestamp: list[int | float | str] = Field(default_factory=list)
    open: list[float] | None = None
    high: list[float] | None = None
    low: list[float] | None = None
    close: list[float] | None = None
    volume: list[float] | None = None
    oi: list[float] | None = None
    iv: list[float | None] | None = None
    strike: list[float] | None = None
    spot: list[float] | None = None

    @model_validator(mode="after")
    def _check_lengths_match(self) -> "RollingOptionsSeries":
        n = len(self.timestamp)
        for field_name in ("open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot"):
            arr = getattr(self, field_name)
            if arr is not None and len(arr) != n:
                raise ValueError(
                    f"Series field '{field_name}' length ({len(arr)}) != timestamp length ({n})"
                )
        return self

    def validate_requested_fields(self, required_data: list[str]) -> list[str]:
        """Return list of requested fields absent from a non-empty series."""
        if not self.timestamp:
            return []
        return [f for f in required_data if getattr(self, f, None) is None]


class RollingOptionsResponse(BaseModel):
    """Validated envelope for POST /v2/charts/rollingoption."""

    model_config = ConfigDict(extra="allow")

    data: dict[str, Any] = Field(default_factory=dict)

    def extract_series(self, option_type: Literal["CALL", "PUT"]) -> RollingOptionsSeries:
        leg_key = "ce" if option_type == "CALL" else "pe"
        if isinstance(self.data.get(leg_key), dict):
            return RollingOptionsSeries.model_validate(self.data[leg_key])
        if "timestamp" in self.data:
            return RollingOptionsSeries.model_validate(self.data)
        if not self.data or (leg_key in self.data and self.data[leg_key] is None):
            return RollingOptionsSeries()
        raise ValueError(
            f"Response 'data' missing expected '{leg_key}' or 'timestamp' structure; keys={sorted(self.data.keys())}"
        )


def redact_response_structure(body: Any, max_sample_items: int = 2) -> Any:
    """Produce a compact structural preview of a response JSON with secrets stripped."""
    if isinstance(body, dict):
        out: dict[str, Any] = {}
        for k, v in body.items():
            kl = k.lower()
            if "token" in kl or "secret" in kl or "authorization" in kl:
                out[k] = "[REDACTED]"
            elif kl in {"dhanclientid", "client-id", "clientid"} and isinstance(v, str):
                out[k] = mask_client_id(v)
            else:
                out[k] = redact_response_structure(v, max_sample_items=max_sample_items)
        return out
    if isinstance(body, list):
        if len(body) <= max_sample_items:
            return [redact_response_structure(x, max_sample_items=max_sample_items) for x in body]
        return {
            "length": len(body),
            "sample_head": body[:max_sample_items],
            "sample_tail": body[-1:],
        }
    return body
