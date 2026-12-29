from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from nifty_research.backtest.straddle_engine import (
    StraddleConfig,
    lookup_lot_size,
    run_straddle_backtest,
)
from nifty_research.core.config import load_execution_costs_config, load_market_specs_config
from nifty_research.data.straddle_downloader import (
    IntradayManifestStore,
    build_strike_offsets,
    build_weekday_chunks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_day_bars(
    td: str,
    strike: float,
    ce_path: list[tuple[str, float, float, float]],  # (time, open, high, close)
    pe_path: list[tuple[str, float, float, float]],
    spot_open: float = 24000.0,
    spot_move: float = 0.0,
) -> pd.DataFrame:
    rows = []
    base_ts = int(pd.Timestamp(f"{td} 09:15:00+05:30").timestamp())
    for i, ((t, o, h, c), (_, po, ph, pc)) in enumerate(zip(ce_path, pe_path)):
        sp = spot_open + spot_move * (i / max(len(ce_path) - 1, 1))
        rows.append(
            {
                "epoch_ts": base_ts + i * 60,
                "timestamp_ist": f"{td}T{t}:00+0530",
                "trade_date": td,
                "time_ist": t,
                "option_type": "CE",
                "relative_offset": "ATM",
                "strike": strike,
                "open": o,
                "high": h,
                "low": min(o, c),
                "close": c,
                "volume": 1000.0,
                "oi": 50000.0,
                "iv": 15.0,
                "spot": sp,
                "source_file": "test.json",
            }
        )
        rows.append(
            {
                "epoch_ts": base_ts + i * 60,
                "timestamp_ist": f"{td}T{t}:00+0530",
                "trade_date": td,
                "time_ist": t,
                "option_type": "PE",
                "relative_offset": "ATM",
                "strike": strike,
                "open": po,
                "high": ph,
                "low": min(po, pc),
                "close": pc,
                "volume": 1000.0,
                "oi": 50000.0,
                "iv": 15.0,
                "spot": sp,
                "source_file": "test.json",
            }
        )
    return pd.DataFrame(rows)


def test_build_weekday_chunks_skips_weekends_and_caps_span():
    # 2025-06-02 is Mon, 2025-06-08 is Sun
    chunks = build_weekday_chunks(date(2025, 6, 2), date(2025, 6, 8))
    assert chunks == [
        (date(2025, 6, 2), date(2025, 6, 3)),
        (date(2025, 6, 4), date(2025, 6, 5)),
        (date(2025, 6, 6), date(2025, 6, 6)),
    ]
    for a, b in chunks:
        assert (b - a).days <= 1
        assert a.weekday() < 5 and b.weekday() < 5


def test_build_strike_offsets():
    assert build_strike_offsets(0) == ["ATM"]
    assert build_strike_offsets(2) == ["ATM", "ATM+1", "ATM-1", "ATM+2", "ATM-2"]
    with pytest.raises(ValueError):
        build_strike_offsets(11)


def test_manifest_store_lifecycle(tmp_path: Path):
    store = IntradayManifestStore(tmp_path / "manifest.sqlite")
    n = store.seed_jobs(
        expiry_flag="WEEK",
        expiry_code=1,
        start_date=date(2025, 6, 2),
        end_date=date(2025, 6, 6),
        max_offset=1,
    )
    assert n == 3 * 2 * 3  # 3 chunks * 2 sides * 3 strikes
    pending = store.fetch_pending(
        expiry_flag="WEEK",
        expiry_code=1,
        start_date=date(2025, 6, 2),
        end_date=date(2025, 6, 6),
        max_offset=1,
        order="newest",
    )
    assert len(pending) == n
    store.mark_job(pending[0]["job_id"], status="COMPLETED", row_count=750, http_status=200)
    store.mark_job(pending[1]["job_id"], status="FAILED", error_message="timeout")
    counts = store.summary_counts(expiry_flag="WEEK", expiry_code=1, max_offset=1)
    assert counts["COMPLETED"] == 1 and counts["FAILED"] == 1 and counts["PENDING"] == n - 2
    assert store.reset_failed(expiry_flag="WEEK", expiry_code=1) == 1
    assert store.summary_counts(expiry_flag="WEEK", expiry_code=1, max_offset=1)["FAILED"] == 0
    cov = store.monthly_coverage_df(expiry_flag="WEEK", expiry_code=1, max_offset=1)
    assert len(cov) == 1 and cov.iloc[0]["completed"] == 1


def test_historical_lot_size_transitions():
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")
    s = specs.lot_size_schedules
    assert lookup_lot_size(date(2021, 6, 30), s) == 75
    assert lookup_lot_size(date(2021, 7, 1), s) == 50
    assert lookup_lot_size(date(2024, 4, 25), s) == 50
    assert lookup_lot_size(date(2024, 4, 26), s) == 25
    assert lookup_lot_size(date(2024, 11, 20), s) == 75
    assert lookup_lot_size(date(2025, 10, 28), s) == 65


def test_straddle_directional_sl_modes():
    costs = load_execution_costs_config(REPO_ROOT / "config" / "execution_costs.yaml")
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")

    # CE shoots up from 100 -> 125 (hits 20% SL=120 at 09:22), then PE decays 100 -> 60 by 15:15.
    ce = [
        ("09:20", 100, 100, 100),
        ("09:21", 100, 101, 100),  # entry at open=100
        ("09:22", 105, 125, 125),  # CE hits 20% SL (120) -> close=125
        ("09:23", 125, 140, 140),
        ("15:15", 150, 155, 150),
    ]
    pe = [
        ("09:20", 100, 100, 100),
        ("09:21", 100, 101, 100),  # entry at open=100
        ("09:22", 95, 96, 95),     # PE drops to 95 when CE hits SL
        ("09:23", 85, 86, 85),
        ("15:15", 60, 62, 60),     # PE decays to 60 at time exit
    ]
    df = _make_day_bars("2025-11-03", 24000.0, ce, pe)

    base_kw = dict(
        entry_time_ist="09:20",
        exit_time_ist="15:15",
        sl_mode="per_leg_pct",
        leg_sl_pct=0.20,
        apply_costs=False,
        apply_slippage=False,
        sizing_mode="fixed_quantity",
        fixed_quantity=10,
    )
    r_both = run_straddle_backtest(df, StraddleConfig(on_single_leg_sl="exit_both", **base_kw), costs, specs)
    r_keep = run_straddle_backtest(df, StraddleConfig(on_single_leg_sl="keep_other_active", **base_kw), costs, specs)
    r_trail = run_straddle_backtest(df, StraddleConfig(on_single_leg_sl="keep_other_trail_to_cost", **base_kw), costs, specs)

    # Exit both at 09:22: CE (100-125)=-25, PE (100-95)=+5 -> -20 * 10 = -200
    assert r_both.trades[0].gross_pnl_inr == pytest.approx(-200.0)
    assert r_both.trades[0].pe_exit_reason == "OTHER_LEG_SL"
    # Keep other active: CE -25, PE holds to 15:15 (100-60)=+40 -> +15 * 10 = +150
    assert r_keep.trades[0].gross_pnl_inr == pytest.approx(150.0)
    assert r_keep.trades[0].pe_exit_reason == "TIME_EXIT"
    # Trail to cost: PE never hits 100 again -> also holds to 15:15 (+150)
    assert r_trail.trades[0].gross_pnl_inr == pytest.approx(150.0)

    # Now make PE bounce back to 105 at 09:23 -> trail_to_cost stops PE at cost (105 close) while keep_active holds!
    pe_whipsaw = [
        ("09:20", 100, 100, 100),
        ("09:21", 100, 101, 100),
        ("09:22", 95, 96, 95),
        ("09:23", 100, 105, 105),  # hits trailed SL=100!
        ("15:15", 60, 62, 60),
    ]
    df2 = _make_day_bars("2025-11-03", 24000.0, ce, pe_whipsaw)
    r_trail2 = run_straddle_backtest(df2, StraddleConfig(on_single_leg_sl="keep_other_trail_to_cost", **base_kw), costs, specs)
    # CE -25, PE stopped at 09:23 close=105 (-5) -> -30 * 10 = -300
    assert r_trail2.trades[0].pe_exit_time_ist == "09:23"
    assert r_trail2.trades[0].gross_pnl_inr == pytest.approx(-300.0)


def test_straddle_slippage_costs_and_filters():
    costs = load_execution_costs_config(REPO_ROOT / "config" / "execution_costs.yaml")
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")
    ce = [("09:15", 100, 100, 100), ("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("15:15", 80, 80, 80)]
    pe = [("09:15", 100, 100, 100), ("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("15:15", 80, 80, 80)]
    df = _make_day_bars("2025-11-03", 24000.0, ce, pe, spot_open=24000.0, spot_move=60.0)

    # Opening range check: day moves too far before entry (09:15 -> 09:20 = 20 pts = 0.083%)
    r_flt = run_straddle_backtest(
        df,
        StraddleConfig(max_opening_range_pct=0.05, sizing_mode="historical_lot"),
        costs,
        specs,
    )
    assert len(r_flt.trades) == 0 and r_flt.skips[0].reason == "OPENING_RANGE_FILTER"

    # With slippage=1.0 pt/leg on 65 qty (2025-11-03 lot size=65):
    # gross_no_slip = ((100-80)+(100-80))*65 = 2600; slip = 4*1.0*65 = 260
    r_ok = run_straddle_backtest(
        df,
        StraddleConfig(
            sizing_mode="historical_lot",
            apply_costs=True,
            apply_slippage=True,
            slippage_points_per_leg=1.0,
        ),
        costs,
        specs,
    )
    tr = r_ok.trades[0]
    assert tr.lot_size == 65
    assert tr.gross_pnl_inr == pytest.approx(2600.0)
    assert tr.total_slippage_inr == pytest.approx(260.0)
    assert tr.total_costs_inr > 0
    assert tr.net_pnl_inr == pytest.approx(2600.0 - 260.0 - tr.total_costs_inr, abs=0.05)


def test_risk_based_sizing_skips_when_one_lot_exceeds_budget():
    costs = load_execution_costs_config(REPO_ROOT / "config" / "execution_costs.yaml")
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")
    ce = [("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("15:15", 80, 80, 80)]
    pe = [("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("15:15", 80, 80, 80)]
    df = _make_day_bars("2025-11-03", 24000.0, ce, pe)
    # 1 lot = 65, credit=200, SL=20% -> planned loss = 200*0.20*65 = 2600
    # Budget = 100_000 * 0.01 = 1000 < 2600 -> must skip!
    r = run_straddle_backtest(
        df,
        StraddleConfig(
            initial_capital_inr=100_000.0,
            sizing_mode="risk_based",
            risk_per_trade_pct=0.01,
            sl_mode="per_leg_pct",
            leg_sl_pct=0.20,
            skip_if_one_lot_exceeds_budget=True,
        ),
        costs,
        specs,
    )
    assert len(r.trades) == 0
    assert r.skips[0].reason == "SIZE_SKIP"


def test_parse_and_rebuild_month_parquet_handles_null_volume_oi(tmp_path: Path):
    import json
    from nifty_research.data.straddle_downloader import (
        parse_raw_rolling_json,
        rebuild_month_parquet,
    )

    raw_root = tmp_path / "raw"
    proc_root = tmp_path / "proc"
    ym_dir = raw_root / "NIFTY" / "WEEK" / "ec1" / "1m" / "2026" / "12"
    ym_dir.mkdir(parents=True)
    jf = ym_dir / "2026-12-01_to_2026-12-02_CALL_ATMplus1.json"
    jf.write_text(
        json.dumps(
            {
                "data": {
                    "ce": {
                        "timestamp": [1796096700, 1796096760],
                        "open": [100.0, 102.0],
                        "high": [103.0, 105.0],
                        "low": [99.0, 100.0],
                        "close": [101.0, 104.0],
                        "volume": [None, 500.0],
                        "oi": [None, None],
                        "iv": [14.0, 14.2],
                        "strike": [25050.0, 25050.0],
                        "spot": [25000.0, 25010.0],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_raw_rolling_json(jf, relative_offset="ATM+1", option_type_hint="CALL")
    assert len(parsed) == 2
    assert parsed["volume"].tolist() == [0.0, 500.0]
    assert parsed["oi"].tolist() == [0.0, 0.0]

    n_rows, out_path = rebuild_month_parquet(
        year=2026,
        month=12,
        raw_root=raw_root,
        processed_root=proc_root,
    )
    assert n_rows == 2 and out_path is not None and out_path.exists()


def test_running_leg_decay_tp_vs_per_leg_decay_tp():
    costs = load_execution_costs_config(REPO_ROOT / "config" / "execution_costs.yaml")
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")

    # CE stops out at 09:22 (125 >= 120), PE decays to 18 (82% drop <= 20) at 09:23, then bounces to 60 at 15:15.
    ce = [
        ("09:20", 100, 100, 100),
        ("09:21", 100, 101, 100),
        ("09:22", 105, 125, 125),  # CE SL hit
        ("09:23", 125, 130, 130),
        ("15:15", 135, 140, 135),
    ]
    pe = [
        ("09:20", 100, 100, 100),
        ("09:21", 100, 101, 100),
        ("09:22", 80, 82, 80),
        ("09:23", 20, 22, 18),     # PE drops >=80% (<=20) AFTER CE stopped out
        ("15:15", 60, 62, 60),
    ]
    df = _make_day_bars("2025-11-03", 24000.0, ce, pe)
    r_run = run_straddle_backtest(
        df,
        StraddleConfig(
            sl_mode="per_leg_pct",
            leg_sl_pct=0.20,
            on_single_leg_sl="keep_other_active",
            target_mode="running_leg_decay_pct",
            leg_tp_decay_pct=0.80,
            apply_costs=False,
            apply_slippage=False,
            sizing_mode="fixed_quantity",
            fixed_quantity=10,
        ),
        costs,
        specs,
    )
    tr = r_run.trades[0]
    assert tr.ce_exit_reason == "LEG_SL" and tr.ce_exit_time_ist == "09:22"
    assert tr.pe_exit_reason == "LEG_DECAY_TP" and tr.pe_exit_time_ist == "09:23"
    # CE (100 - 125) = -25, PE (100 - 18) = +82 -> +57 * 10 = +570
    assert tr.gross_pnl_inr == pytest.approx(570.0)

    # Also verify running_leg_decay_pct does NOT fire while BOTH legs are still open
    ce_flat = [("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("09:22", 100, 105, 105), ("15:15", 100, 102, 100)]
    pe_drop = [("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("09:22", 20, 20, 15), ("15:15", 50, 52, 50)]
    df_open = _make_day_bars("2025-11-03", 24000.0, ce_flat, pe_drop)
    r_wait = run_straddle_backtest(
        df_open,
        StraddleConfig(
            sl_mode="per_leg_pct", leg_sl_pct=0.20, on_single_leg_sl="keep_other_active",
            target_mode="running_leg_decay_pct", leg_tp_decay_pct=0.80,
            apply_costs=False, apply_slippage=False, sizing_mode="fixed_quantity", fixed_quantity=10,
        ),
        costs, specs,
    )
    assert r_wait.trades[0].pe_exit_reason == "TIME_EXIT"
    r_indep = run_straddle_backtest(
        df_open,
        StraddleConfig(
            sl_mode="per_leg_pct", leg_sl_pct=0.20, on_single_leg_sl="keep_other_active",
            target_mode="per_leg_decay_pct", leg_tp_decay_pct=0.80,
            apply_costs=False, apply_slippage=False, sizing_mode="fixed_quantity", fixed_quantity=10,
        ),
        costs, specs,
    )
    assert r_indep.trades[0].pe_exit_reason == "LEG_DECAY_TP" and r_indep.trades[0].pe_exit_time_ist == "09:22"


def test_monthly_scale_up_modes():
    from nifty_research.backtest.straddle_engine import resolve_scaled_lots

    # Disabled -> always fixed_lots
    c_off = StraddleConfig(fixed_lots=1, enable_monthly_scale_up=False, scale_lots_per_month=2)
    assert resolve_scaled_lots(c_off, td=date(2025, 6, 1), anchor_ym=(2024, 1)) == 1

    # From beginning
    c_beg = StraddleConfig(
        fixed_lots=1, enable_monthly_scale_up=True, scale_lots_per_month=2, scale_start_mode="from_beginning"
    )
    assert resolve_scaled_lots(c_beg, td=date(2023, 12, 15), anchor_ym=(2023, 12)) == 1
    assert resolve_scaled_lots(c_beg, td=date(2024, 1, 5), anchor_ym=(2023, 12)) == 3
    assert resolve_scaled_lots(c_beg, td=date(2024, 2, 10), anchor_ym=(2023, 12)) == 5

    # From specific year (2024) + optional cap
    c_yr = StraddleConfig(
        fixed_lots=1,
        enable_monthly_scale_up=True,
        scale_lots_per_month=2,
        scale_start_mode="from_year",
        scale_start_year=2024,
        scale_max_lots=4,
    )
    assert resolve_scaled_lots(c_yr, td=date(2023, 12, 20), anchor_ym=(2021, 1)) == 1
    assert resolve_scaled_lots(c_yr, td=date(2024, 1, 10), anchor_ym=(2021, 1)) == 1
    assert resolve_scaled_lots(c_yr, td=date(2024, 2, 10), anchor_ym=(2021, 1)) == 3
    assert resolve_scaled_lots(c_yr, td=date(2024, 3, 10), anchor_ym=(2021, 1)) == 4  # capped at 4


def test_weekly_dte_filter_and_min_entry_iv():
    from nifty_research.backtest.straddle_engine import weekly_dte_for_date

    # Pre-Sep 2025: Thursday is 0DTE, Wednesday is 1DTE
    assert weekly_dte_for_date(date(2025, 8, 28)) == 0  # Thu
    assert weekly_dte_for_date(date(2025, 8, 27)) == 1  # Wed
    # Post-Sep 2025: Tuesday is 0DTE, Monday is 1DTE
    assert weekly_dte_for_date(date(2025, 9, 2)) == 0   # Tue
    assert weekly_dte_for_date(date(2025, 9, 1)) == 1   # Mon
    assert weekly_dte_for_date(date(2025, 9, 4)) == 5   # Thu is no longer expiry!

    costs = load_execution_costs_config(REPO_ROOT / "config" / "execution_costs.yaml")
    specs = load_market_specs_config(REPO_ROOT / "config" / "market_specs.yaml")
    ce = [("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("15:15", 80, 80, 80)]
    pe = [("09:20", 100, 100, 100), ("09:21", 100, 100, 100), ("15:15", 80, 80, 80)]
    df = _make_day_bars("2025-11-03", 24000.0, ce, pe)  # Monday = 1DTE, IV = 15%

    r_dte = run_straddle_backtest(df, StraddleConfig(allowed_dtes=[0]), costs, specs)
    assert len(r_dte.trades) == 0 and r_dte.skips[0].reason == "DTE_FILTER"

    r_dte_ok = run_straddle_backtest(df, StraddleConfig(allowed_dtes=[0, 1]), costs, specs)
    assert len(r_dte_ok.trades) == 1

    r_iv = run_straddle_backtest(df, StraddleConfig(min_entry_iv=18.0), costs, specs)
    assert len(r_iv.trades) == 0 and r_iv.skips[0].reason == "IV_LOW_FILTER"



