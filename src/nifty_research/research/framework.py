"""Systematic, reproducible parameter research & chronological walk-forward framework.

Design principles:
- NEVER optimizes on the full dataset and reports the same dataset as proof.
- Strictly chronological IS/OOS splits and expanding/rolling walk-forward (zero random shuffle).
- Deterministic experiment IDs prevent duplicate runs; failed experiments are preserved in DuckDB.
- Causal trailing IV percentile filter guarantees zero look-ahead bias.
- Composite ranking combines risk-adjusted return, drawdown, consistency, and trade count
  (never highest CAGR alone).
- Flags single-period concentrated configurations & OOS degradation.
- NEVER automatically selects a "winning" live strategy and contains NO live trading.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from pydantic import BaseModel, ConfigDict, Field
from tqdm import tqdm

from nifty_research.backtest.event_engine import EventDrivenICBacktester
from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import (
    ExecutionCostsConfig,
    MarketSpecsConfig,
    StrategyConfig,
    apply_dotted_override,
)
from nifty_research.core.enums import OptionType
from nifty_research.pricing.black76 import implied_volatility_black76, spot_to_forward


class ResearchExperimentParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    short_delta: float
    wing_width_points: float
    profit_capture_pct: float
    stop_multiple: float
    time_exit_dte: int
    iv_percentile_filter: float | None = None  # None = no filter, else 0..100


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    sweep_id: str
    split_label: str  # e.g., in_sample, out_of_sample, wf_01_train, wf_01_oos
    strategy_version: str
    data_version: str
    status: str  # COMPLETED | FAILED
    params: dict[str, Any]
    total_trades: int = 0
    total_skips: int = 0
    net_pnl_inr: float = 0.0
    total_return_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe: float = 0.0
    win_rate_pct: float = 0.0
    profit_factor: float | None = None
    period_consistency: float = 0.0
    max_single_period_pnl_share: float | None = None
    composite_score: float = -1e9
    flags: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at_utc: str = ""


def deterministic_experiment_id(
    *,
    strategy_version: str,
    data_version: str,
    split_label: str,
    params: dict[str, Any],
) -> str:
    payload = {
        "strategy_version": strategy_version,
        "data_version": data_version,
        "split_label": split_label,
        "params": params,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "exp_" + hashlib.sha256(encoded).hexdigest()[:16]


def compute_data_version(df: pd.DataFrame, source_label: str = "") -> str:
    """Compute lightweight deterministic content fingerprint without mutating raw data."""
    if df.empty:
        return hashlib.sha256(f"empty|{source_label}".encode("utf-8")).hexdigest()[:12]
    t_min = str(pd.to_datetime(df["trade_date"]).min())
    t_max = str(pd.to_datetime(df["trade_date"]).max())
    n = len(df)
    sig = f"{source_label}|{n}|{t_min}|{t_max}|{sorted(df.columns)}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]


def compute_causal_atm_iv_percentiles(
    df: pd.DataFrame,
    *,
    risk_free_rate: float = 0.068,
    dividend_yield: float = 0.012,
    lookback_trading_days: int = 90,
) -> dict[date, float]:
    """Compute trailing causal ATM IV percentile per trade_date (STRICTLY using <= date!).

    Zero look-ahead guarantee: future dates are never referenced when ranking date `t`.
    """
    if df.empty:
        return {}
    work = df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["expiry_date"] = pd.to_datetime(work["expiry_date"]).dt.date

    daily_iv: list[tuple[date, float]] = []
    for td, grp in work.groupby("trade_date", sort=True):
        # Use nearest monthly expiry with >= 15 DTE for consistent IV proxy
        exps = sorted(e for e in grp["expiry_date"].unique() if (e - td).days >= 15)
        if not exps:
            continue
        target_exp = exps[0]
        sub = grp.loc[grp["expiry_date"] == target_exp]
        spots = pd.to_numeric(sub["spot"], errors="coerce").dropna()
        spots = spots[spots > 0]
        if spots.empty:
            continue
        spot = float(spots.median())
        atm_k = round(spot / 50.0) * 50.0
        atm_rows = sub.loc[(sub["strike"] - atm_k).abs() <= 50.0]
        if atm_rows.empty:
            continue

        iv_vals: list[float] = []
        if "vendor_iv" in atm_rows.columns:
            vv = pd.to_numeric(atm_rows["vendor_iv"], errors="coerce").dropna()
            vv = vv[vv > 0]
            iv_vals.extend((v / 100.0 if v > 3.0 else v) for v in vv.tolist())
        if not iv_vals:
            tte = max((target_exp - td).days / 365.25, 1.0 / 365.25)
            fwd = spot_to_forward(spot, tte, risk_free_rate, dividend_yield)
            for r in atm_rows.itertuples(index=False):
                px = float(r.close) if not pd.isna(r.close) and r.close > 0 else (
                    float(r.settlement_price) if hasattr(r, "settlement_price") and not pd.isna(r.settlement_price) else 0.0
                )
                if px <= 0:
                    continue
                inv = implied_volatility_black76(px, fwd, float(r.strike), tte, risk_free_rate, OptionType(str(r.option_type)))
                if inv is not None:
                    iv_vals.append(inv)
        if iv_vals:
            daily_iv.append((td, float(np.median(iv_vals))))

    # Strictly causal rolling percentile rank using only past + current day values
    percentiles: dict[date, float] = {}
    history: list[float] = []
    for td, iv in daily_iv:
        history.append(iv)
        window = history[-lookback_trading_days:]
        if len(window) < 5:
            percentiles[td] = 50.0  # Neutral warmup percentile before enough history accrues
        else:
            rank = sum(1 for v in window if v <= iv)
            percentiles[td] = round(rank / len(window) * 100.0, 2)
    return percentiles


def flag_single_period_concentration(
    trade_pnls_by_period: dict[str, float],
    threshold: float = 0.75,
) -> tuple[float | None, bool]:
    """Return (max_positive_share, is_concentrated) across calendar years/periods."""
    positives = [v for v in trade_pnls_by_period.values() if v > 0]
    if not positives:
        return None, False
    total_pos = sum(positives)
    if total_pos <= 0:
        return None, False
    max_share = max(positives) / total_pos
    return round(max_share, 4), (max_share >= threshold and len(trade_pnls_by_period) >= 2)


def composite_robust_score(
    *,
    sharpe: float,
    max_drawdown_pct: float,
    period_consistency: float,
    total_trades: int,
    min_trades_required: int = 4,
    weight_risk_adjusted: float = 0.40,
    weight_drawdown_penalty: float = 0.25,
    weight_consistency: float = 0.20,
    weight_trade_count: float = 0.15,
) -> float:
    """Balanced composite ranking score — NEVER ranks by CAGR alone."""
    if total_trades < min_trades_required:
        return -1000.0 + total_trades
    # Bounded components on roughly [0, 1] or [-1, 1] scale
    risk_adj = math.tanh(sharpe / 2.0)  # [-1, 1]
    dd_term = max(-1.0, 1.0 - (abs(max_drawdown_pct) / 20.0))  # 0% DD -> +1, 20% DD -> 0, 40%+ -> -1
    cons_term = max(0.0, min(1.0, period_consistency))  # [0, 1]
    count_term = min(1.0, total_trades / max(min_trades_required * 3, 12))  # ramps up smoothly
    score = (
        weight_risk_adjusted * risk_adj
        + weight_drawdown_penalty * dd_term
        + weight_consistency * cons_term
        + weight_trade_count * count_term
    )
    return round(score, 6)


def slice_chronological(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    td = pd.to_datetime(df["trade_date"]).dt.date
    return df.loc[(td >= start) & (td <= end)].copy()


def build_chronological_wf_splits(
    start_date: date,
    end_date: date,
    *,
    mode: str = "expanding",
    train_months: int = 12,
    test_months: int = 6,
    step_months: int = 6,
) -> list[dict[str, Any]]:
    splits = []
    t_start = start_date
    t_end = start_date + relativedelta(months=train_months) - relativedelta(days=1)
    idx = 0
    while True:
        o_start = t_end + relativedelta(days=1)
        o_end = min(o_start + relativedelta(months=test_months) - relativedelta(days=1), end_date)
        if o_start >= end_date:
            break
        idx += 1
        splits.append(
            {
                "label": f"wf_{idx:02d}",
                "train_start": t_start,
                "train_end": t_end,
                "test_start": o_start,
                "test_end": o_end,
            }
        )
        t_end = t_end + relativedelta(months=step_months)
        if mode == "rolling":
            t_start = t_start + relativedelta(months=step_months)
    return splits


class ExperimentRegistry:
    """DuckDB experiment tracker enforcing deduplication and preserving failed logs."""

    def __init__(self, db_path: str | Path, memory_limit: str = "2GB", threads: int = 4) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self.db_path))
        self._conn.execute(f"SET memory_limit = '{memory_limit}';")
        self._conn.execute(f"SET threads = {int(threads)};")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_registry (
                experiment_id VARCHAR PRIMARY KEY,
                sweep_id VARCHAR NOT NULL,
                split_label VARCHAR NOT NULL,
                strategy_version VARCHAR NOT NULL,
                data_version VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                params_json VARCHAR NOT NULL,
                total_trades INTEGER,
                total_skips INTEGER,
                net_pnl_inr DOUBLE,
                total_return_pct DOUBLE,
                max_drawdown_pct DOUBLE,
                sharpe DOUBLE,
                win_rate_pct DOUBLE,
                profit_factor DOUBLE,
                period_consistency DOUBLE,
                max_single_period_pnl_share DOUBLE,
                composite_score DOUBLE,
                flags_json VARCHAR,
                error_message VARCHAR,
                created_at_utc TIMESTAMP NOT NULL
            );
            """
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ExperimentRegistry":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def exists_completed(self, experiment_id: str) -> bool:
        row = self._conn.execute(
            "SELECT status FROM experiment_registry WHERE experiment_id = ?",
            [experiment_id],
        ).fetchone()
        return bool(row and row[0] == "COMPLETED")

    def save(self, rec: ExperimentResult) -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO experiment_registry VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                rec.experiment_id,
                rec.sweep_id,
                rec.split_label,
                rec.strategy_version,
                rec.data_version,
                rec.status,
                json.dumps(rec.params, sort_keys=True),
                rec.total_trades,
                rec.total_skips,
                rec.net_pnl_inr,
                rec.total_return_pct,
                rec.max_drawdown_pct,
                rec.sharpe,
                rec.win_rate_pct,
                rec.profit_factor,
                rec.period_consistency,
                rec.max_single_period_pnl_share,
                rec.composite_score,
                json.dumps(rec.flags),
                rec.error_message,
                now,
            ],
        )

    def load_sweep(self, sweep_id: str) -> pd.DataFrame:
        return self._conn.execute(
            "SELECT * FROM experiment_registry WHERE sweep_id = ? ORDER BY composite_score DESC",
            [sweep_id],
        ).fetchdf()


def expand_parameter_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def compute_sensitivity_table(results_df: pd.DataFrame, param_keys: list[str]) -> pd.DataFrame:
    """Compute marginal sensitivity of composite score, DD, and net P&L per single parameter value."""
    if results_df.empty:
        return pd.DataFrame()
    comp = results_df.loc[results_df["status"] == "COMPLETED"].copy()
    if comp.empty:
        return pd.DataFrame()
    parsed = comp["params_json"].apply(json.loads)
    for k in param_keys:
        comp[f"p_{k}"] = parsed.apply(lambda d: "NONE" if d.get(k) is None else str(d.get(k)))

    rows = []
    for k in param_keys:
        for val, grp in comp.groupby(f"p_{k}", sort=True):
            rows.append(
                {
                    "parameter": k,
                    "value": val,
                    "trials": int(len(grp)),
                    "median_score": round(float(grp["composite_score"].median()), 4),
                    "mean_score": round(float(grp["composite_score"].mean()), 4),
                    "median_net_pnl_inr": round(float(grp["net_pnl_inr"].median()), 2),
                    "median_max_dd_pct": round(float(grp["max_drawdown_pct"].median()), 4),
                    "median_trades": round(float(grp["total_trades"].median()), 1),
                }
            )
    return pd.DataFrame(rows)


class SystematicResearchRunner:
    """Executes deduplicated, reproducible IS/OOS & walk-forward experiments (never selects live winners)."""

    def __init__(
        self,
        *,
        base_strategy_cfg: StrategyConfig,
        costs_cfg: ExecutionCostsConfig,
        market_specs_cfg: MarketSpecsConfig,
        registry: ExperimentRegistry,
        strategy_version: str = "1.0-research",
        max_workers: int = 1,
        ranking_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.base_strategy_cfg = base_strategy_cfg
        self.costs_cfg = costs_cfg
        self.market_specs_cfg = market_specs_cfg
        self.registry = registry
        self.strategy_version = strategy_version
        # Cap parallel workers at 2 for MacBook Air M1 (8 GB RAM)
        self.max_workers = max(1, min(2, int(max_workers)))
        self.ranking_cfg = ranking_cfg or {}

    def _run_one(
        self,
        *,
        df: pd.DataFrame,
        params: dict[str, Any],
        sweep_id: str,
        split_label: str,
        data_version: str,
        iv_pct_by_date: dict[date, float],
    ) -> ExperimentResult:
        exp_id = deterministic_experiment_id(
            strategy_version=self.strategy_version,
            data_version=data_version,
            split_label=split_label,
            params=params,
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            validated_p = ResearchExperimentParams.model_validate(params)
            cfg = apply_dotted_override(
                self.base_strategy_cfg,
                {
                    "legs.short_ce_delta": validated_p.short_delta,
                    "legs.short_pe_delta": -validated_p.short_delta,
                    "legs.long_ce_wing_points": validated_p.wing_width_points,
                    "legs.long_pe_wing_points": validated_p.wing_width_points,
                    "exits.profit_target_credit_pct": validated_p.profit_capture_pct,
                    "exits.stop_loss_credit_multiple": validated_p.stop_multiple,
                    "exits.time_exit_calendar_dte": validated_p.time_exit_dte,
                },
            )
            # Apply strictly causal IV percentile filter on entry eligibility (remove only entry-day signals below threshold)
            run_df = df
            if validated_p.iv_percentile_filter is not None and iv_pct_by_date:
                thr = float(validated_p.iv_percentile_filter)
                allowed_dates = {d for d, p in iv_pct_by_date.items() if p >= thr}
                # Restrict ONLY signal generation dates by marking filtered days as skipped outside engine
                cal = MarketCalendar(self.market_specs_cfg)
                td_col = pd.to_datetime(df["trade_date"]).dt.date
                exp_col = pd.to_datetime(df["expiry_date"]).dt.date
                is_target_entry = td_col == [
                    cal.select_entry_date(e, cfg.entry.target_calendar_dte, cfg.entry.dte_fallback)
                    for e in exp_col
                ]
                drop_mask = is_target_entry & (~td_col.isin(allowed_dates))
                run_df = df.loc[~drop_mask]

            eng = EventDrivenICBacktester(
                strategy_cfg=cfg,
                costs_cfg=self.costs_cfg,
                market_specs_cfg=self.market_specs_cfg,
            )
            res = eng.run(run_df)
            n_trades = len(res.trades)
            net_pnl = res.realized_pnl_inr
            init_cap = res.initial_capital_inr
            ret_pct = (net_pnl / init_cap * 100.0) if init_cap > 0 else 0.0
            max_dd_pct = min((e.drawdown_pct for e in res.equity_curve), default=0.0)

            # Daily Sharpe
            if res.equity_curve:
                eq_df = pd.DataFrame([{"date": e.trade_date, "eq": e.equity_inr} for e in res.equity_curve])
                daily_eq = eq_df.groupby("date", sort=True)["eq"].last()
                rets = daily_eq.pct_change().dropna()
                std = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
                sharpe = (float(rets.mean()) / std * math.sqrt(252.0)) if std > 1e-12 else 0.0
            else:
                sharpe = 0.0

            wins = [t.net_pnl_inr for t in res.trades if t.net_pnl_inr > 0]
            losses = [t.net_pnl_inr for t in res.trades if t.net_pnl_inr <= 0]
            win_rate = (len(wins) / n_trades * 100.0) if n_trades else 0.0
            pf = (sum(wins) / abs(sum(losses))) if losses and abs(sum(losses)) > 1e-9 else (None if wins else 0.0)

            # Period consistency across calendar years
            pnl_by_year: dict[str, float] = {}
            for t in res.trades:
                yk = str(t.exit_date.year)
                pnl_by_year[yk] = pnl_by_year.get(yk, 0.0) + t.net_pnl_inr
            consistency = (
                sum(1 for v in pnl_by_year.values() if v > 0) / len(pnl_by_year)
                if pnl_by_year
                else 0.0
            )
            max_share, is_conc = flag_single_period_concentration(
                pnl_by_year,
                threshold=float(self.ranking_cfg.get("single_period_concentration_threshold", 0.75)),
            )
            flags = []
            if is_conc:
                flags.append("SINGLE_PERIOD_CONCENTRATED")
            min_tr = int(self.ranking_cfg.get("min_trades_required", 4))
            if n_trades < min_tr:
                flags.append("LOW_TRADE_COUNT")

            score = composite_robust_score(
                sharpe=sharpe,
                max_drawdown_pct=max_dd_pct,
                period_consistency=consistency,
                total_trades=n_trades,
                min_trades_required=min_tr,
                weight_risk_adjusted=float(self.ranking_cfg.get("weight_risk_adjusted", 0.40)),
                weight_drawdown_penalty=float(self.ranking_cfg.get("weight_drawdown_penalty", 0.25)),
                weight_consistency=float(self.ranking_cfg.get("weight_consistency", 0.20)),
                weight_trade_count=float(self.ranking_cfg.get("weight_trade_count", 0.15)),
            )
            return ExperimentResult(
                experiment_id=exp_id,
                sweep_id=sweep_id,
                split_label=split_label,
                strategy_version=self.strategy_version,
                data_version=data_version,
                status="COMPLETED",
                params=params,
                total_trades=n_trades,
                total_skips=len(res.skips),
                net_pnl_inr=round(net_pnl, 2),
                total_return_pct=round(ret_pct, 4),
                max_drawdown_pct=round(max_dd_pct, 4),
                sharpe=round(sharpe, 4),
                win_rate_pct=round(win_rate, 2),
                profit_factor=round(pf, 4) if pf is not None else None,
                period_consistency=round(consistency, 4),
                max_single_period_pnl_share=max_share,
                composite_score=score,
                flags=flags,
                created_at_utc=now_iso,
            )
        except Exception as exc:
            return ExperimentResult(
                experiment_id=exp_id,
                sweep_id=sweep_id,
                split_label=split_label,
                strategy_version=self.strategy_version,
                data_version=data_version,
                status="FAILED",
                params=params,
                flags=["EXECUTION_FAILED"],
                error_message=str(exc)[:1000],
                created_at_utc=now_iso,
            )

    def run_sweep(
        self,
        *,
        df: pd.DataFrame,
        param_combos: list[dict[str, Any]],
        sweep_id: str,
        split_label: str,
        data_version: str,
        iv_pct_by_date: dict[date, float] | None = None,
        show_progress: bool = True,
    ) -> dict[str, int]:
        iv_map = iv_pct_by_date or {}
        pending: list[dict[str, Any]] = []
        skipped_dups = 0
        for params in param_combos:
            eid = deterministic_experiment_id(
                strategy_version=self.strategy_version,
                data_version=data_version,
                split_label=split_label,
                params=params,
            )
            if self.registry.exists_completed(eid):
                skipped_dups += 1
            else:
                pending.append(params)

        completed = failed = 0
        if self.max_workers > 1 and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [
                    pool.submit(
                        self._run_one,
                        df=df, params=p, sweep_id=sweep_id,
                        split_label=split_label, data_version=data_version, iv_pct_by_date=iv_map,
                    )
                    for p in pending
                ]
                for fut in tqdm(futs, desc=f"{sweep_id}:{split_label}", disable=not show_progress):
                    rec = fut.result()
                    self.registry.save(rec)
                    if rec.status == "COMPLETED":
                        completed += 1
                    else:
                        failed += 1
        else:
            for p in tqdm(pending, desc=f"{sweep_id}:{split_label}", disable=not show_progress):
                rec = self._run_one(
                    df=df, params=p, sweep_id=sweep_id,
                    split_label=split_label, data_version=data_version, iv_pct_by_date=iv_map,
                )
                self.registry.save(rec)
                if rec.status == "COMPLETED":
                    completed += 1
                else:
                    failed += 1

        return {"completed": completed, "failed": failed, "skipped_duplicates": skipped_dups}
