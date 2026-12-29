from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import requests

from nifty_research.core.config import DhanConfig
from nifty_research.data.dhan_archive import RawResponseArchive
from nifty_research.data.dhan_client import (
    DhanAPIError,
    DhanAuthError,
    DhanHTTPError,
    DhanRateLimitError,
    DhanRollingOptionsClient,
    DhanValidationError,
    split_date_range_chunks,
)
from nifty_research.data.dhan_schemas import (
    RollingOptionsRequest,
    mask_client_id,
    redact_response_structure,
    sanitize_text,
)

FAKE_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTYifQ.secret_sig"
FAKE_CLIENT_ID = "1100998877"


class _MockResponse:
    def __init__(self, status_code: int, body: Any, is_json: bool = True) -> None:
        self.status_code = status_code
        self._body = body
        self._is_json = is_json
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self) -> Any:
        if not self._is_json:
            raise ValueError("not json")
        return self._body


class _MockSession:
    def __init__(self, responses: list[_MockResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request(self, *, method: str, url: str, headers: dict, json: Any, timeout: int) -> _MockResponse:
        self.calls.append(
            {"method": method, "url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _make_cfg(max_retries: int = 3) -> DhanConfig:
    return DhanConfig(requests_per_second=100.0, max_retries=max_retries, timeout_seconds=10)


def _valid_ce_body() -> dict[str, Any]:
    return {
        "data": {
            "ce": {
                "timestamp": [1735704900, 1735704960],
                "open": [120.5, 121.0],
                "high": [122.0, 123.5],
                "low": [119.5, 120.0],
                "close": [121.0, 122.5],
                "iv": [13.8, 13.9],
                "volume": [1500, 1800],
                "oi": [100000, 101200],
                "strike": [23700.0, 23700.0],
                "spot": [23710.2, 23715.4],
            }
        }
    }


def test_request_schema_enforces_live_date_limit_and_enums() -> None:
    req = RollingOptionsRequest(
        fromDate=date(2025, 6, 2),
        toDate=date(2025, 6, 3),  # 2 inclusive days (toDate - fromDate == 1) -> OK live
        interval=1,
        expiryFlag="MONTH",
        expiryCode=1,
        strike="ATM+5",
        drvOptionType="CALL",
    )
    assert req.to_api_payload()["interval"] == 1
    assert req.to_api_payload()["securityId"] == "13"

    with pytest.raises(ValueError, match="at most 2 inclusive days"):
        RollingOptionsRequest(
            fromDate=date(2025, 6, 2),
            toDate=date(2025, 6, 4),  # 3 inclusive days -> rejected live with DH-905
        )

    with pytest.raises(ValueError, match="expiryCode"):
        RollingOptionsRequest(
            fromDate=date(2025, 6, 2),
            toDate=date(2025, 6, 2),
            expiryCode=0,
        )

    with pytest.raises(ValueError, match="Invalid strike offset"):
        RollingOptionsRequest(fromDate=date(2025, 1, 1), toDate=date(2025, 1, 2), strike="24000")

    with pytest.raises(ValueError, match="interval"):
        RollingOptionsRequest(fromDate=date(2025, 1, 1), toDate=date(2025, 1, 2), interval=7)

    chunks = split_date_range_chunks(date(2025, 1, 1), date(2025, 2, 15), max_days=30)
    assert chunks == [(date(2025, 1, 1), date(2025, 1, 30)), (date(2025, 1, 31), date(2025, 2, 15))]


def test_missing_token_raises_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DHAN_ACCESS_TOKEN", raising=False)
    with pytest.raises(DhanAuthError, match="DHAN_ACCESS_TOKEN"):
        DhanRollingOptionsClient(_make_cfg())


def test_validate_auth_success_and_redaction() -> None:
    session = _MockSession(
        [
            _MockResponse(
                200,
                {
                    "dhanClientId": FAKE_CLIENT_ID,
                    "tokenValidity": "25/12/2026 09:00",
                    "activeSegment": "Equity, Derivative",
                    "ddpi": "Active",
                    "mtf": "Deactive",
                    "dataPlan": "Active",
                    "dataValidity": "2027-01-15 23:59:59",
                },
            )
        ]
    )
    client = DhanRollingOptionsClient(
        _make_cfg(), access_token=FAKE_TOKEN, client_id=FAKE_CLIENT_ID, session=session  # type: ignore[arg-type]
    )
    profile = client.validate_auth()
    summary = profile.redacted_summary()
    assert summary["dhanClientId"] == "***877"
    assert FAKE_CLIENT_ID not in json.dumps(summary)
    assert FAKE_TOKEN not in json.dumps(summary)
    assert session.calls[0]["headers"]["access-token"] == FAKE_TOKEN
    assert session.calls[0]["url"].endswith("/profile")


def test_fetch_archives_raw_json_before_validation_and_never_logs_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = _MockSession([_MockResponse(200, _valid_ce_body())])
    archive = RawResponseArchive(tmp_path / "raw")
    client = DhanRollingOptionsClient(
        _make_cfg(),
        access_token=FAKE_TOKEN,
        client_id=FAKE_CLIENT_ID,
        session=session,  # type: ignore[arg-type]
        archive=archive,
    )
    with caplog.at_level(logging.INFO):
        res = client.fetch_rolling_options(
            from_date=date(2025, 1, 1),
            to_date=date(2025, 1, 2),
            strike="ATM",
            option_type="CALL",
            expiry_flag="MONTH",
            expiry_code=1,
            interval_minutes=1,
        )
    assert res["row_count"] == 2
    assert res["raw_path"] is not None
    raw_file = Path(res["raw_path"])
    assert raw_file.exists()
    raw_text = raw_file.read_text(encoding="utf-8")
    assert FAKE_TOKEN not in raw_text
    assert FAKE_CLIENT_ID not in raw_text
    assert FAKE_TOKEN not in caplog.text
    assert FAKE_CLIENT_ID not in caplog.text
    assert "***877" in caplog.text


def test_validation_error_still_persists_raw_response(tmp_path: Path) -> None:
    bad_body = {
        "data": {
            "ce": {
                "timestamp": [1735704900, 1735704960],
                "open": [120.5],  # Mismatched length!
            }
        }
    }
    session = _MockSession([_MockResponse(200, bad_body)])
    archive = RawResponseArchive(tmp_path / "raw")
    client = DhanRollingOptionsClient(
        _make_cfg(),
        access_token=FAKE_TOKEN,
        client_id=FAKE_CLIENT_ID,
        session=session,  # type: ignore[arg-type]
        archive=archive,
    )
    with pytest.raises(DhanValidationError, match="length"):
        client.fetch_rolling_options(
            from_date=date(2025, 1, 1),
            to_date=date(2025, 1, 2),
            strike="ATM",
            option_type="CALL",
        )
    archived_files = list((tmp_path / "raw").rglob("*.json"))
    assert len(archived_files) == 1


def test_retry_exponential_backoff_on_429_and_timeout() -> None:
    sleeps: list[float] = []
    session = _MockSession(
        [
            _MockResponse(429, {"errorCode": "DH-904", "errorType": "Rate_Limit", "errorMessage": "Too many requests"}),
            requests.Timeout("read timed out"),
            _MockResponse(200, _valid_ce_body()),
        ]
    )
    client = DhanRollingOptionsClient(
        _make_cfg(max_retries=3),
        access_token=FAKE_TOKEN,
        client_id=FAKE_CLIENT_ID,
        session=session,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )
    res = client.fetch_rolling_options(
        from_date=date(2025, 1, 1),
        to_date=date(2025, 1, 2),
        strike="ATM",
        option_type="CALL",
    )
    assert res["row_count"] == 2
    assert len(session.calls) == 3
    assert len(sleeps) == 2
    assert sleeps[1] >= sleeps[0]


def test_http_error_vs_dhan_api_error_separation() -> None:
    # 1) DH-901 -> DhanAuthError (no retry)
    s_auth = _MockSession(
        [_MockResponse(401, {"errorCode": "DH-901", "errorType": "Invalid_Authentication", "errorMessage": "Token expired"})]
    )
    c_auth = DhanRollingOptionsClient(_make_cfg(), access_token=FAKE_TOKEN, client_id=FAKE_CLIENT_ID, session=s_auth)  # type: ignore[arg-type]
    with pytest.raises(DhanAuthError, match="DH-901"):
        c_auth.validate_auth()
    assert len(s_auth.calls) == 1

    # 2) HTTP 200 with nested Data API error 807 -> DhanAuthError
    s_807 = _MockSession([_MockResponse(200, {"status": "failure", "data": {"807": "Access token is expired"}})])
    c_807 = DhanRollingOptionsClient(_make_cfg(), access_token=FAKE_TOKEN, client_id=FAKE_CLIENT_ID, session=s_807)  # type: ignore[arg-type]
    with pytest.raises(DhanAuthError, match="807"):
        c_807.fetch_rolling_options(from_date=date(2025, 1, 1), to_date=date(2025, 1, 2), strike="ATM", option_type="CALL")

    # 3) HTTP 400 structured DH-905 -> DhanAPIError (not DhanAuthError)
    s_api = _MockSession([_MockResponse(400, {"errorCode": "DH-905", "errorType": "Input_Exception", "errorMessage": "Bad strike"})])
    c_api = DhanRollingOptionsClient(_make_cfg(), access_token=FAKE_TOKEN, client_id=FAKE_CLIENT_ID, session=s_api)  # type: ignore[arg-type]
    with pytest.raises(DhanAPIError) as exc_info:
        c_api.fetch_rolling_options(from_date=date(2025, 1, 1), to_date=date(2025, 1, 2), strike="ATM", option_type="CALL")
    assert not isinstance(exc_info.value, DhanAuthError)
    assert exc_info.value.error_code == "DH-905"

    # 4) HTTP 404 non-JSON HTML -> DhanHTTPError
    s_http = _MockSession([_MockResponse(404, "<html>Not Found</html>", is_json=False)])
    c_http = DhanRollingOptionsClient(_make_cfg(), access_token=FAKE_TOKEN, client_id=FAKE_CLIENT_ID, session=s_http)  # type: ignore[arg-type]
    with pytest.raises(DhanHTTPError, match="HTTP 404"):
        c_http.validate_auth()

    # 5) Repeated HTTP 503 exhausts retries -> DhanRateLimitError
    s_503 = _MockSession([_MockResponse(503, {"message": "down"}), _MockResponse(503, {"message": "down"})])
    c_503 = DhanRollingOptionsClient(
        _make_cfg(max_retries=2), access_token=FAKE_TOKEN, client_id=FAKE_CLIENT_ID, session=s_503, sleep_fn=lambda _: None  # type: ignore[arg-type]
    )
    with pytest.raises(DhanRateLimitError):
        c_503.validate_auth()
    assert len(s_503.calls) == 2


def test_secret_sanitizers() -> None:
    msg = f"Failed using {FAKE_TOKEN} for client {FAKE_CLIENT_ID}"
    clean = sanitize_text(msg, secrets=(FAKE_TOKEN, FAKE_CLIENT_ID))
    assert FAKE_TOKEN not in clean
    assert FAKE_CLIENT_ID not in clean
    assert mask_client_id(FAKE_CLIENT_ID) == "***877"
    red = redact_response_structure({"dhanClientId": FAKE_CLIENT_ID, "accessToken": FAKE_TOKEN, "data": [1, 2, 3, 4]})
    assert red["dhanClientId"] == "***877"
    assert red["accessToken"] == "[REDACTED]"
    assert red["data"]["length"] == 4
