from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
from dateutil.relativedelta import relativedelta

from nifty_research.analytics.metrics import compute_metrics
from nifty_research.backtest.engine import BacktestEngine
from nifty_research.core.config import (
    ExecutionCostsConfig,
    MarketSpecsConfig,
    OptimizationConfig,
    StrategyConfig,
    apply_dotted_override,
)
from nifty_research.core.metadata_db import MetadataDB


@dataclass(frozen=True)
class WalkForwardSplit:
    label: str
    train_start: date
    train_end: date
    test_start: date
    test_end: date


def build_walk_forward_splits(
    start_date: date,
    end_date: date,
    *,
    mode: str = "expanding",
    train_months: int = 24,
    test_months: int = 12,
    step_months: int = 12,
) -> list[WalkForwardSplit]:
    splits: list[WalkForwardSplit] = []
    idx = 0
    cursor_train_start = start_date
    cursor_train_end = start_date + relativedelta(months=train_months) - relativedelta(days=1)

    while True:
        test_start = cursor_train_end + relativedelta(days=1)
        test_end = test_start + relativedelta(months=test_months) - relativedelta(days=1)
        if test_start >= end_date:
            break
        actual_test_end = min(test_end, end_date)
        idx += 1
        splits.append(
            WalkForwardSplit(
                label=f"wf_{idx:02d}",
                train_start=cursor_train_start,
                train_end=cursor_train_end,
                test_start=test_start,
                test_end=actual_test_end,
            )
        )
        cursor_train_end = cursor_train_end + relativedelta(months=step_months)
        if mode == "rolling":
            cursor_train_start = cursor_train_start + relativedelta(months=step_months)
    return splits


def _expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def _filter_by_expiry_window(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Slice dataset by trade_date strictly without peeking beyond `end`."""
    td = pd.to_datetime(df["trade_date"]).dt.date
    return df.loc[(td >= start) & (td <= end)].copy()


def _score_metric(metrics: dict[str, Any], metric_name: str, min_trades: int) -> float:
    if metrics.get("total_trades", 0) < min_trades:
        return float("-inf")
    val = metrics.get(metric_name)
    if val is None:
        return float("-inf")
    return float(val)


def run_parameter_sweep(
    contracts_df: pd.DataFrame,
    *,
    base_strategy_cfg: StrategyConfig,
    costs_cfg: ExecutionCostsConfig,
    market_specs_cfg: MarketSpecsConfig,
    param_grid: dict[str, list[Any]],
    ranking_metric: str = "calmar_like_score",
    min_trades_required: int = 5,
    db: MetadataDB | None = None,
    sweep_id: str | None = None,
    split_label: str = "full",
) -> pd.DataFrame:
    sid = sweep_id or f"sweep_{uuid.uuid4().hex[:8]}"
    combos = _expand_grid(param_grid)
    rows: list[dict[str, Any]] = []

    for i, overrides in enumerate(combos, start=1):
        cfg = apply_dotted_override(base_strategy_cfg, overrides)
        engine = BacktestEngine(
            strategy_cfg=cfg,
            costs_cfg=costs_cfg,
            market_specs_cfg=market_specs_cfg,
        )
        res = engine.run(contracts_df, data_source=f"{sid}:{split_label}")
        metrics = compute_metrics(res)
        trial_id = f"t{i:04d}_{uuid.uuid4().hex[:6]}"
        if db is not None:
            db.save_optimization_trial(
                sweep_id=sid,
                trial_id=trial_id,
                params=overrides,
                metrics=metrics,
                run_id=res.manifest.run_id,
                split_label=split_label,
            )
        row = {
            "sweep_id": sid,
            "trial_id": trial_id,
            "split_label": split_label,
            "score": _score_metric(metrics, ranking_metric, min_trades_required),
            "total_trades": metrics["total_trades"],
            "total_skips": metrics["total_skips"],
            "total_net_pnl_inr": metrics["total_net_pnl_inr"],
            "total_return_pct": metrics["total_return_pct"],
            "max_drawdown_pct": metrics["max_drawdown_pct"],
            "sharpe": metrics["sharpe"],
            "sortino": metrics["sortino"],
            "calmar_like_score": metrics["calmar_like_score"],
            "profit_factor": metrics["profit_factor"],
            "win_rate_pct": metrics["win_rate_pct"],
        }
        for k, v in overrides.items():
            row[f"param.{k}"] = v
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("score", ascending=False).reset_index(drop=True)
    return out


def run_walk_forward(
    contracts_df: pd.DataFrame,
    *,
    base_strategy_cfg: StrategyConfig,
    costs_cfg: ExecutionCostsConfig,
    market_specs_cfg: MarketSpecsConfig,
    opt_cfg: OptimizationConfig,
    db: MetadataDB | None = None,
    sweep_id: str | None = None,
) -> pd.DataFrame:
    """Execute expanding or rolling walk-forward evaluation strictly separating train and OOS windows."""
    if contracts_df.empty:
        return pd.DataFrame()
    td_series = pd.to_datetime(contracts_df["trade_date"]).dt.date
    splits = build_walk_forward_splits(
        start_date=td_series.min(),
        end_date=td_series.max(),
        mode=opt_cfg.walk_forward.mode,
        train_months=opt_cfg.walk_forward.train_months,
        test_months=opt_cfg.walk_forward.test_months,
        step_months=opt_cfg.walk_forward.step_months,
    )
    sid = sweep_id or f"wf_{uuid.uuid4().hex[:8]}"
    oos_rows: list[dict[str, Any]] = []

    for split in splits:
        train_df = _filter_by_expiry_window(contracts_df, split.train_start, split.train_end)
        test_df = _filter_by_expiry_window(contracts_df, split.test_start, split.test_end)
        if train_df.empty or test_df.empty:
            continue

        sweep_res = run_parameter_sweep(
            train_df,
            base_strategy_cfg=base_strategy_cfg,
            costs_cfg=costs_cfg,
            market_specs_cfg=market_specs_cfg,
            param_grid=opt_cfg.parameter_grid,
            ranking_metric=opt_cfg.ranking_metric,
            min_trades_required=opt_cfg.min_trades_required,
            db=db,
            sweep_id=sid,
            split_label=f"{split.label}_train",
        )
        if sweep_res.empty:
            continue

        best = sweep_res.iloc[0]
        best_overrides = {
            k.removeprefix("param."): best[k]
            for k in sweep_res.columns
            if k.startswith("param.")
        }
        # Convert numpy scalars back to plain Python types
        clean_overrides = {
            k: (v.item() if hasattr(v, "item") else v) for k, v in best_overrides.items()
        }
        oos_cfg = apply_dotted_override(base_strategy_cfg, clean_overrides)
        engine = BacktestEngine(
            strategy_cfg=oos_cfg,
            costs_cfg=costs_cfg,
            market_specs_cfg=market_specs_cfg,
        )
        oos_result = engine.run(test_df, data_source=f"{sid}:{split.label}_oos")
        oos_metrics = compute_metrics(oos_result)
        if db is not None:
            db.save_optimization_trial(
                sweep_id=sid,
                trial_id=f"{split.label}_oos",
                params=clean_overrides,
                metrics=oos_metrics,
                run_id=oos_result.manifest.run_id,
                split_label=f"{split.label}_oos",
            )
        oos_rows.append(
            {
                "sweep_id": sid,
                "split": split.label,
                "train_window": f"{split.train_start} → {split.train_end}",
                "test_window": f"{split.test_start} → {split.test_end}",
                "selected_params": clean_overrides,
                "train_score": best["score"],
                "oos_trades": oos_metrics["total_trades"],
                "oos_skips": oos_metrics["total_skips"],
                "oos_net_pnl_inr": oos_metrics["total_net_pnl_inr"],
                "oos_return_pct": oos_metrics["total_return_pct"],
                "oos_max_dd_pct": oos_metrics["max_drawdown_pct"],
                "oos_sharpe": oos_metrics["sharpe"],
                "oos_win_rate_pct": oos_metrics["win_rate_pct"],
            }
        )
    return pd.DataFrame(oos_rows)
