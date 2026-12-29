from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from nifty_research.core.enums import JobStatus
from nifty_research.core.models import RunManifest, SkipEvent, TradeRecord


class MetadataDB:
    """DuckDB store for incremental download checkpoints, data audits, and experiment tracking.

    Memory-capped for MacBook Air M1 (8 GB RAM).
    """

    def __init__(
        self,
        db_path: str | Path,
        memory_limit: str = "2GB",
        threads: int = 4,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory_limit = memory_limit
        self.threads = threads
        self._conn = duckdb.connect(str(self.db_path))
        self._conn.execute(f"SET memory_limit = '{memory_limit}';")
        self._conn.execute(f"SET threads = {int(threads)};")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MetadataDB":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS download_jobs (
                job_key VARCHAR PRIMARY KEY,
                endpoint VARCHAR NOT NULL,
                underlying VARCHAR NOT NULL,
                expiry_flag VARCHAR NOT NULL,
                expiry_code INTEGER NOT NULL,
                option_type VARCHAR NOT NULL,
                relative_strike VARCHAR NOT NULL,
                interval_minutes INTEGER NOT NULL,
                trade_date DATE NOT NULL,
                status VARCHAR NOT NULL,
                attempts INTEGER DEFAULT 0,
                row_count INTEGER DEFAULT 0,
                raw_path VARCHAR,
                sha256 VARCHAR,
                error_message VARCHAR,
                updated_at TIMESTAMP NOT NULL
            );

            CREATE TABLE IF NOT EXISTS data_quality_audits (
                audit_id VARCHAR PRIMARY KEY,
                created_at TIMESTAMP NOT NULL,
                stage VARCHAR NOT NULL,
                dataset_path VARCHAR NOT NULL,
                total_rows BIGINT NOT NULL,
                invalid_ohlc_rows BIGINT NOT NULL,
                stale_rows BIGINT NOT NULL,
                duplicate_rows BIGINT NOT NULL,
                missing_spot_rows BIGINT NOT NULL,
                missing_iv_rows BIGINT NOT NULL,
                notes VARCHAR
            );

            CREATE TABLE IF NOT EXISTS runs (
                run_id VARCHAR PRIMARY KEY,
                created_at_utc TIMESTAMP NOT NULL,
                strategy_name VARCHAR NOT NULL,
                strategy_version VARCHAR NOT NULL,
                config_hash VARCHAR NOT NULL,
                git_sha VARCHAR,
                data_source VARCHAR NOT NULL,
                data_start_date DATE,
                data_end_date DATE,
                initial_capital_inr DOUBLE NOT NULL,
                params_json VARCHAR NOT NULL,
                metrics_json VARCHAR NOT NULL,
                notes VARCHAR
            );

            CREATE TABLE IF NOT EXISTS trades (
                run_id VARCHAR NOT NULL,
                position_id VARCHAR NOT NULL,
                expiry_date DATE NOT NULL,
                entry_timestamp TIMESTAMP NOT NULL,
                exit_timestamp TIMESTAMP NOT NULL,
                entry_date DATE NOT NULL,
                exit_date DATE NOT NULL,
                entry_calendar_dte INTEGER NOT NULL,
                exit_calendar_dte INTEGER NOT NULL,
                holding_calendar_days INTEGER NOT NULL,
                entry_spot DOUBLE NOT NULL,
                exit_spot DOUBLE NOT NULL,
                lots INTEGER NOT NULL,
                lot_size INTEGER NOT NULL,
                short_ce_strike DOUBLE NOT NULL,
                long_ce_strike DOUBLE NOT NULL,
                short_pe_strike DOUBLE NOT NULL,
                long_pe_strike DOUBLE NOT NULL,
                short_ce_entry_delta DOUBLE,
                short_pe_entry_delta DOUBLE,
                initial_net_credit_points DOUBLE NOT NULL,
                initial_net_credit_ref_points DOUBLE NOT NULL,
                exit_cost_to_close_points DOUBLE NOT NULL,
                exit_cost_to_close_ref_points DOUBLE NOT NULL,
                max_expiry_loss_points DOUBLE NOT NULL,
                planned_expiry_risk_inr DOUBLE NOT NULL,
                estimated_margin_inr DOUBLE NOT NULL,
                gross_pnl_inr DOUBLE NOT NULL,
                total_costs_inr DOUBLE NOT NULL,
                total_slippage_inr DOUBLE NOT NULL,
                net_pnl_inr DOUBLE NOT NULL,
                return_on_risk_pct DOUBLE NOT NULL,
                return_on_margin_pct DOUBLE NOT NULL,
                credit_captured_pct DOUBLE NOT NULL,
                exit_reason VARCHAR NOT NULL,
                mfe_inr DOUBLE NOT NULL,
                mae_inr DOUBLE NOT NULL,
                notes VARCHAR,
                PRIMARY KEY (run_id, position_id)
            );

            CREATE TABLE IF NOT EXISTS skip_events (
                run_id VARCHAR NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                trade_date DATE NOT NULL,
                expiry_date DATE,
                calendar_dte INTEGER,
                reason VARCHAR NOT NULL,
                detail VARCHAR NOT NULL,
                required_risk_one_lot_inr DOUBLE,
                risk_budget_inr DOUBLE,
                lot_size INTEGER,
                spot DOUBLE
            );

            CREATE TABLE IF NOT EXISTS optimization_trials (
                sweep_id VARCHAR NOT NULL,
                trial_id VARCHAR NOT NULL,
                created_at_utc TIMESTAMP NOT NULL,
                params_json VARCHAR NOT NULL,
                metrics_json VARCHAR NOT NULL,
                run_id VARCHAR,
                split_label VARCHAR,
                PRIMARY KEY (sweep_id, trial_id)
            );
            """
        )

    def get_job_status(self, job_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT status FROM download_jobs WHERE job_key = ?", [job_key]
        ).fetchone()
        return str(row[0]) if row else None

    def upsert_download_job(
        self,
        *,
        job_key: str,
        endpoint: str,
        underlying: str,
        expiry_flag: str,
        expiry_code: int,
        option_type: str,
        relative_strike: str,
        interval_minutes: int,
        trade_date: date,
        status: JobStatus,
        attempts: int = 1,
        row_count: int = 0,
        raw_path: str | None = None,
        sha256: str | None = None,
        error_message: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self._conn.execute(
            """
            INSERT INTO download_jobs (
                job_key, endpoint, underlying, expiry_flag, expiry_code,
                option_type, relative_strike, interval_minutes, trade_date,
                status, attempts, row_count, raw_path, sha256, error_message, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (job_key) DO UPDATE SET
                status = excluded.status,
                attempts = download_jobs.attempts + 1,
                row_count = excluded.row_count,
                raw_path = COALESCE(excluded.raw_path, download_jobs.raw_path),
                sha256 = COALESCE(excluded.sha256, download_jobs.sha256),
                error_message = excluded.error_message,
                updated_at = excluded.updated_at
            """,
            [
                job_key,
                endpoint,
                underlying,
                expiry_flag,
                expiry_code,
                option_type,
                relative_strike,
                interval_minutes,
                trade_date,
                status.value,
                attempts,
                row_count,
                raw_path,
                sha256,
                error_message,
                now,
            ],
        )

    def download_summary(self) -> pd.DataFrame:
        return self._conn.execute(
            """
            SELECT status, COUNT(*) AS jobs, COALESCE(SUM(row_count), 0) AS total_rows
            FROM download_jobs
            GROUP BY status
            ORDER BY status
            """
        ).fetchdf()

    def record_audit(
        self,
        *,
        audit_id: str,
        stage: str,
        dataset_path: str,
        total_rows: int,
        invalid_ohlc_rows: int,
        stale_rows: int,
        duplicate_rows: int,
        missing_spot_rows: int,
        missing_iv_rows: int,
        notes: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO data_quality_audits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                audit_id,
                now,
                stage,
                dataset_path,
                total_rows,
                invalid_ohlc_rows,
                stale_rows,
                duplicate_rows,
                missing_spot_rows,
                missing_iv_rows,
                notes,
            ],
        )

    def save_run(
        self,
        manifest: RunManifest,
        trades: list[TradeRecord],
        skips: list[SkipEvent],
    ) -> None:
        created_naive = manifest.created_at_utc.replace(tzinfo=None)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                manifest.run_id,
                created_naive,
                manifest.strategy_name,
                manifest.strategy_version,
                manifest.config_hash,
                manifest.git_sha,
                manifest.data_source,
                manifest.data_start_date,
                manifest.data_end_date,
                manifest.initial_capital_inr,
                json.dumps(manifest.params_json, sort_keys=True),
                json.dumps(manifest.metrics_json, sort_keys=True),
                manifest.notes,
            ],
        )
        self._conn.execute("DELETE FROM trades WHERE run_id = ?", [manifest.run_id])
        self._conn.execute("DELETE FROM skip_events WHERE run_id = ?", [manifest.run_id])

        if trades:
            rows = []
            for t in trades:
                rows.append(
                    (
                        t.run_id,
                        t.position_id,
                        t.expiry_date,
                        t.entry_timestamp.replace(tzinfo=None),
                        t.exit_timestamp.replace(tzinfo=None),
                        t.entry_date,
                        t.exit_date,
                        t.entry_calendar_dte,
                        t.exit_calendar_dte,
                        t.holding_calendar_days,
                        t.entry_spot,
                        t.exit_spot,
                        t.lots,
                        t.lot_size,
                        t.short_ce_strike,
                        t.long_ce_strike,
                        t.short_pe_strike,
                        t.long_pe_strike,
                        t.short_ce_entry_delta,
                        t.short_pe_entry_delta,
                        t.initial_net_credit_points,
                        t.initial_net_credit_ref_points,
                        t.exit_cost_to_close_points,
                        t.exit_cost_to_close_ref_points,
                        t.max_expiry_loss_points,
                        t.planned_expiry_risk_inr,
                        t.estimated_margin_inr,
                        t.gross_pnl_inr,
                        t.total_costs_inr,
                        t.total_slippage_inr,
                        t.net_pnl_inr,
                        t.return_on_risk_pct,
                        t.return_on_margin_pct,
                        t.credit_captured_pct,
                        t.exit_reason.value,
                        t.mfe_inr,
                        t.mae_inr,
                        t.notes,
                    )
                )
            self._conn.executemany(
                "INSERT INTO trades VALUES (" + ",".join(["?"] * 38) + ")",
                rows,
            )

        if skips:
            s_rows = [
                (
                    s.run_id,
                    s.timestamp.replace(tzinfo=None),
                    s.trade_date,
                    s.expiry_date,
                    s.calendar_dte,
                    s.reason.value,
                    s.detail,
                    s.required_risk_one_lot_inr,
                    s.risk_budget_inr,
                    s.lot_size,
                    s.spot,
                )
                for s in skips
            ]
            self._conn.executemany(
                "INSERT INTO skip_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                s_rows,
            )

    def save_optimization_trial(
        self,
        *,
        sweep_id: str,
        trial_id: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        run_id: str | None = None,
        split_label: str = "full",
    ) -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO optimization_trials VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                sweep_id,
                trial_id,
                now,
                json.dumps(params, sort_keys=True),
                json.dumps(metrics, sort_keys=True),
                run_id,
                split_label,
            ],
        )

    def list_runs(self) -> pd.DataFrame:
        return self._conn.execute(
            "SELECT * FROM runs ORDER BY created_at_utc DESC"
        ).fetchdf()

    def load_trades(self, run_id: str) -> pd.DataFrame:
        return self._conn.execute(
            "SELECT * FROM trades WHERE run_id = ? ORDER BY entry_timestamp", [run_id]
        ).fetchdf()

    def load_skips(self, run_id: str) -> pd.DataFrame:
        return self._conn.execute(
            "SELECT * FROM skip_events WHERE run_id = ? ORDER BY timestamp", [run_id]
        ).fetchdf()

    def load_optimization_trials(self, sweep_id: str | None = None) -> pd.DataFrame:
        if sweep_id:
            return self._conn.execute(
                "SELECT * FROM optimization_trials WHERE sweep_id = ? ORDER BY created_at_utc",
                [sweep_id],
            ).fetchdf()
        return self._conn.execute(
            "SELECT * FROM optimization_trials ORDER BY created_at_utc DESC"
        ).fetchdf()

    def query_parquet(self, sql: str) -> pd.DataFrame:
        """Execute read-only analytical SQL directly against partitioned Parquet files."""
        return self._conn.execute(sql).fetchdf()
