from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from nifty_research.core.config import (
    load_execution_costs_config,
    load_market_specs_config,
    load_strategy_config,
)
from nifty_research.core.enums import OptionType
from nifty_research.pricing.black76 import black76_price, spot_to_forward
from nifty_research.research.framework import (
    ExperimentRegistry,
    ExperimentResult,
    SystematicResearchRunner,
    build_chronological_wf_splits,
    composite_robust_score,
    compute_causal_atm_iv_percentiles,
    deterministic_experiment_id,
    flag_single_period_concentration,
)


def test_deterministic_id_dedup_and_failed_log_preservation(tmp_path: Path) -> None:
    p = {
        "short_delta": 0.20,
        "wing_width_points": 500,
        "profit_capture_pct": 0.50,
        "stop_multiple": 2.0,
        "time_exit_dte": 21,
        "iv_percentile_filter": None,
    }
    id1 = deterministic_experiment_id(strategy_version="1.0", data_version="abc", split_label="in_sample", params=p)
    id2 = deterministic_experiment_id(strategy_version="1.0", data_version="abc", split_label="in_sample", params=dict(reversed(list(p.items()))))
    assert id1 == id2

    with ExperimentRegistry(tmp_path / "exp.duckdb") as reg:
        # Save a FAILED experiment -> preserved in registry
        reg.save(
            ExperimentResult(
                experiment_id="exp_fail1",
                sweep_id="sw1",
                split_label="in_sample",
                strategy_version="1.0",
                data_version="abc",
                status="FAILED",
                params=p,
                error_message="boom",
            )
        )
        assert not reg.exists_completed("exp_fail1")
        loaded = reg.load_sweep("sw1")
        assert len(loaded) == 1 and loaded["status"].iloc[0] == "FAILED" and loaded["error_message"].iloc[0] == "boom"

        # Save a COMPLETED experiment -> duplicate runner must skip it
        reg.save(
            ExperimentResult(
                experiment_id=id1,
                sweep_id="sw1",
                split_label="in_sample",
                strategy_version="1.0",
                data_version="abc",
                status="COMPLETED",
                params=p,
                total_trades=10,
                composite_score=0.5,
            )
        )
        runner = SystematicResearchRunner(
            base_strategy_cfg=load_strategy_config("config/strategy_ic_45dte.yaml"),
            costs_cfg=load_execution_costs_config("config/execution_costs.yaml"),
            market_specs_cfg=load_market_specs_config("config/market_specs.yaml"),
            registry=reg,
            strategy_version="1.0",
        )
        stats = runner.run_sweep(
            df=pd.DataFrame(),
            param_combos=[p],
            sweep_id="sw1",
            split_label="in_sample",
            data_version="abc",
            show_progress=False,
        )
        assert stats == {"completed": 0, "failed": 0, "skipped_duplicates": 1}


def test_causal_iv_percentile_has_no_future_lookahead() -> None:
    def _make_series(iv_last: float) -> pd.DataFrame:
        rows = []
        base_dt = date(2025, 1, 1)
        exp = date(2025, 3, 27)
        for i in range(10):
            td = base_dt + pd.Timedelta(days=i)
            iv = 0.12 + 0.002 * i if i < 9 else iv_last
            tte = (exp - td).days / 365.0
            fwd = spot_to_forward(24000.0, tte, 0.068, 0.012)
            px = black76_price(fwd, 24000.0, tte, iv, 0.068, OptionType.CE)
            rows.append(
                {
                    "trade_date": td,
                    "expiry_date": exp,
                    "strike": 24000.0,
                    "option_type": "CE",
                    "close": px,
                    "spot": 24000.0,
                }
            )
        return pd.DataFrame(rows)

    p1 = compute_causal_atm_iv_percentiles(_make_series(iv_last=0.14))
    p2 = compute_causal_atm_iv_percentiles(_make_series(iv_last=0.50))  # Huge future IV spike on day 9!
    # Every historical date BEFORE day 9 must have IDENTICAL percentile rank!
    for i in range(9):
        td = date(2025, 1, 1) + pd.Timedelta(days=i)
        assert p1[td] == p2[td]


def test_composite_ranking_and_single_period_concentration_flag() -> None:
    balanced = composite_robust_score(sharpe=1.2, max_drawdown_pct=-4.0, period_consistency=1.0, total_trades=15)
    fragile = composite_robust_score(sharpe=1.2, max_drawdown_pct=-30.0, period_consistency=0.33, total_trades=4)
    tiny = composite_robust_score(sharpe=5.0, max_drawdown_pct=0.0, period_consistency=1.0, total_trades=2, min_trades_required=4)
    assert balanced > fragile > tiny

    share, flagged = flag_single_period_concentration({"2024": 1000.0, "2025": 95000.0, "2026": -2000.0}, threshold=0.75)
    assert flagged is True and share is not None and share > 0.9

    share_ok, flagged_ok = flag_single_period_concentration({"2024": 10000.0, "2025": 12000.0, "2026": 11000.0}, threshold=0.75)
    assert flagged_ok is False and share_ok is not None and share_ok < 0.4


def test_chronological_walk_forward_splits_strictly_ordered() -> None:
    splits = build_chronological_wf_splits(
        date(2024, 7, 1), date(2026, 12, 24), mode="expanding", train_months=12, test_months=6, step_months=6
    )
    assert len(splits) >= 2
    for s in splits:
        assert s["train_start"] < s["train_end"] < s["test_start"] <= s["test_end"]
