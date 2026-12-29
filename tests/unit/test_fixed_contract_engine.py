from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config
from nifty_research.data.fixed_contract_engine import (
    BarClassification,
    FixedContractReconstructor,
    REQUIRED_OUTPUT_COLUMNS,
    ReconstructionConfig,
)


def _cal() -> MarketCalendar:
    return MarketCalendar(load_market_specs_config("config/market_specs.yaml"))


def _write_raw(
    path: Path,
    *,
    option_type: str,
    strike_offset: str,
    expiry_code: int,
    timestamps: list[str],
    strikes: list[float | None],
    spots: list[float],
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    volumes: list[float],
    ois: list[float],
    ivs: list[float],
) -> Path:
    leg_key = "ce" if option_type == "CALL" else "pe"
    other_key = "pe" if leg_key == "ce" else "ce"
    env = {
        "request": {
            "exchangeSegment": "NSE_FNO",
            "interval": 1,
            "securityId": "13",
            "instrument": "OPTIDX",
            "expiryFlag": "MONTH",
            "expiryCode": expiry_code,
            "strike": strike_offset,
            "drvOptionType": option_type,
            "requiredData": ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"],
            "fromDate": "2025-06-02",
            "toDate": "2025-06-02",
        },
        "response": {
            "data": {
                leg_key: {
                    "timestamp": timestamps,
                    "strike": strikes,
                    "spot": spots,
                    "open": opens,
                    "high": highs,
                    "low": lows,
                    "close": closes,
                    "volume": volumes,
                    "oi": ois,
                    "iv": ivs,
                },
                other_key: None,
            }
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(env), encoding="utf-8")
    return path


def test_fixed_strike_shifts_from_atm_plus_1_to_atm_minus_2(tmp_path: Path) -> None:
    """Hand-crafted rolling data: fixed strike 24650 CE migrates ATM+1 -> ATM -> ATM-1 -> ATM-2 as spot rises."""
    # T1 (09:15): spot=24600 -> 24650 is ATM+1
    # T2 (09:16): spot=24650 -> 24650 is ATM
    # T3 (09:17): spot=24700 -> 24650 is ATM-1
    # T4 (09:18): spot=24750 -> 24650 is ATM-2
    f_plus1 = _write_raw(
        tmp_path / "ce_plus1.json",
        option_type="CALL",
        strike_offset="ATM+1",
        expiry_code=2,
        timestamps=["2025-06-02T09:15:00+05:30"],
        strikes=[24650.0],
        spots=[24600.0],
        opens=[700.0], highs=[705.0], lows=[698.0], closes=[702.0],
        volumes=[100.0], ois=[1000.0], ivs=[13.5],
    )
    f_atm = _write_raw(
        tmp_path / "ce_atm.json",
        option_type="CALL",
        strike_offset="ATM",
        expiry_code=2,
        timestamps=["2025-06-02T09:16:00+05:30"],
        strikes=[24650.0],
        spots=[24650.0],
        opens=[720.0], highs=[725.0], lows=[719.0], closes=[724.0],
        volumes=[0.0],  # Genuine zero-volume bar!
        ois=[1000.0], ivs=[13.6],
    )
    f_minus1 = _write_raw(
        tmp_path / "ce_minus1.json",
        option_type="CALL",
        strike_offset="ATM-1",
        expiry_code=2,
        timestamps=["2025-06-02T09:17:00+05:30"],
        strikes=[24650.0],
        spots=[24700.0],
        opens=[750.0], highs=[755.0], lows=[748.0], closes=[752.0],
        volumes=[200.0], ois=[1100.0], ivs=[13.7],
    )
    f_minus2 = _write_raw(
        tmp_path / "ce_minus2.json",
        option_type="CALL",
        strike_offset="ATM-2",
        expiry_code=2,
        timestamps=["2025-06-02T09:18:00+05:30"],
        strikes=[24650.0],
        spots=[24750.0],
        opens=[780.0], highs=[785.0], lows=[779.0], closes=[784.0],
        volumes=[300.0], ois=[1200.0], ivs=[13.8],
    )
    # Separate PE history at the exact same strike 24650 -> must stay separate!
    f_pe = _write_raw(
        tmp_path / "pe_atm.json",
        option_type="PUT",
        strike_offset="ATM",
        expiry_code=2,
        timestamps=["2025-06-02T09:16:00+05:30"],
        strikes=[24650.0],
        spots=[24650.0],
        opens=[400.0], highs=[405.0], lows=[398.0], closes=[401.0],
        volumes=[150.0], ois=[900.0], ivs=[14.0],
    )

    eng = FixedContractReconstructor(_cal(), ReconstructionConfig())
    contracts_df, _, transitions_df, report = eng.reconstruct_from_files(
        [f_plus1, f_atm, f_minus1, f_minus2, f_pe]
    )

    assert all(col in contracts_df.columns for col in REQUIRED_OUTPUT_COLUMNS)
    assert report["unique_fixed_contracts"] == 2
    assert report["ce_contracts"] == 1
    assert report["pe_contracts"] == 1

    ce = contracts_df.loc[contracts_df["option_type"] == "CE"].reset_index(drop=True)
    assert len(ce) == 4
    assert ce["source_relative_strike"].tolist() == ["ATM+1", "ATM", "ATM-1", "ATM-2"]
    assert ce["expiry_date"].iloc[0] == date(2025, 7, 31)  # ec=2 on 2025-06-02
    assert ce["bar_status"].iloc[1] == BarClassification.GENUINE_ZERO_VOLUME_BAR.value
    assert ce["source_raw_file"].nunique() == 4  # Provenance preserved per bar
    assert ce["source_sha256"].str.len().eq(64).all()

    # Exact 3 offset transitions: ATM+1->ATM, ATM->ATM-1, ATM-1->ATM-2
    assert len(transitions_df) == 3
    assert list(zip(transitions_df["from_offset"], transitions_df["to_offset"])) == [
        ("ATM+1", "ATM"),
        ("ATM", "ATM-1"),
        ("ATM-1", "ATM-2"),
    ]
    assert report["offset_to_strike_verification"]["exact_match_pct"] == 100.0


def test_detects_missing_strike_invalid_ohlc_conflicting_dups_and_mapping_mismatch(tmp_path: Path) -> None:
    f1 = _write_raw(
        tmp_path / "f1.json",
        option_type="CALL",
        strike_offset="ATM",
        expiry_code=1,
        timestamps=[
            "2025-06-02T09:15:00+05:30",  # valid bar
            "2025-06-02T09:16:00+05:30",  # missing strike -> MUST NOT infer!
            "2025-06-02T09:17:00+05:30",  # invalid OHLC (high < close)
            "2025-06-02T09:18:00+05:30",  # inconsistent mapping (offset ATM but strike 25000 vs spot 24600)
        ],
        strikes=[24600.0, None, 24600.0, 25000.0],
        spots=[24600.0, 24600.0, 24600.0, 24600.0],
        opens=[400.0, 400.0, 400.0, 200.0],
        highs=[405.0, 405.0, 395.0, 205.0],
        lows=[399.0, 399.0, 390.0, 198.0],
        closes=[402.0, 402.0, 410.0, 201.0],
        volumes=[100.0, 100.0, 100.0, 100.0],
        ois=[1000.0, 1000.0, 1000.0, 1000.0],
        ivs=[14.0, 14.0, 14.0, 14.0],
    )
    # Conflicting duplicate at 09:15 for 24600 CE
    f2 = _write_raw(
        tmp_path / "f2.json",
        option_type="CALL",
        strike_offset="ATM",
        expiry_code=1,
        timestamps=["2025-06-02T09:15:00+05:30"],
        strikes=[24600.0],
        spots=[24600.0],
        opens=[450.0], highs=[455.0], lows=[445.0], closes=[452.0],
        volumes=[500.0], ois=[1000.0], ivs=[14.5],
    )

    eng = FixedContractReconstructor(_cal(), ReconstructionConfig())
    contracts_df, gaps_df, _, report = eng.reconstruct_from_files([f1, f2])

    # Missing-strike row MUST go to gaps_df as UNAVAILABLE_STRIKE, NOT reconstructed!
    assert (gaps_df["reason"] == BarClassification.UNAVAILABLE_STRIKE.value).sum() >= 1
    assert report["anomalies"]["conflicting_duplicate_ohlc_groups"] == 1
    assert report["anomalies"]["invalid_ohlc_or_price_bars"] == 1
    assert report["anomalies"]["inconsistent_strike_mapping_bars"] == 1
    assert contracts_df["is_duplicate_conflict"].any()
    assert not contracts_df.isna()["close"].any()  # No fabricated NaN-filled rows added


def test_five_state_classification_including_not_yet_existed_and_api_failure(tmp_path: Path) -> None:
    f1 = _write_raw(
        tmp_path / "ec2_atm.json",
        option_type="CALL",
        strike_offset="ATM",
        expiry_code=2,
        timestamps=["2025-06-02T09:15:00+05:30"],
        strikes=[24600.0],
        spots=[24600.0],
        opens=[700.0], highs=[705.0], lows=[698.0], closes=[702.0],
        volumes=[100.0], ois=[1000.0], ivs=[13.5],
    )
    manifest_path = tmp_path / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "entries": {
                    "fail1": {
                        "job_id": "NIFTY|MONTH|EC2|1m|2025-06-02_2025-06-02|CALL|ATM+2",
                        "from_date": "2025-06-02",
                        "to_date": "2025-06-02",
                        "option_type": "CALL",
                        "strike": "ATM+2",
                        "expiry_code": 2,
                        "status": "FAILED",
                        "error_message": "HTTP 503",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    eng = FixedContractReconstructor(_cal(), ReconstructionConfig())
    contracts_df, _, _, report = eng.reconstruct_from_files(
        [f1],
        manifest_paths=[manifest_path],
        # Force listing date AFTER 2025-06-02 to verify CONTRACT_NOT_YET_EXISTED counter
        contract_listing_dates={"NIFTY|2025-07-31|24600|CE": date(2025, 6, 15)},
    )
    bs = report["bar_status_counts"]
    assert bs[BarClassification.API_FAILURE.value] == 1
    assert bs[BarClassification.CONTRACT_NOT_YET_EXISTED.value] == 375
    assert len(contracts_df) == 1
