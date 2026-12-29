from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nifty_research.core.enums import EvaluationMode, ExpiryType, RiskBasis, SlippageMode


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Cfg):
    data_root: Path = Path("data_store")
    raw_dir: Path = Path("data_store/raw/dhan_rollingoption")
    normalized_spot_dir: Path = Path("data_store/normalized/spot_ohlcv")
    normalized_options_dir: Path = Path("data_store/normalized/options_rolling")
    reconstructed_dir: Path = Path("data_store/reconstructed/options_contracts")
    metadata_db: Path = Path("data_store/metadata.duckdb")
    reports_dir: Path = Path("data_store/reports")


class DuckDBConfig(_Cfg):
    memory_limit: str = "2GB"
    threads: int = 4


class ParquetConfig(_Cfg):
    compression: str = "zstd"
    compression_level: int = 3


class DhanConfig(_Cfg):
    base_url: str = "https://api.dhan.co/v2"
    rolling_endpoint: str = "/charts/rollingoption"
    requests_per_second: float = 4.0
    max_retries: int = 5
    timeout_seconds: int = 30
    default_interval_minutes: int = 1
    max_days_per_request: int = 2
    default_chunk_days: int = 1
    underlying_security_id: str = "13"
    underlying_segment: str = "NSE_FNO"
    underlying_instrument: str = "OPTIDX"
    spot_segment: str = "IDX_I"
    spot_instrument: str = "INDEX"


class BaseConfig(_Cfg):
    project_name: str = "nifty_options_research"
    timezone: str = "Asia/Kolkata"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    duckdb: DuckDBConfig = Field(default_factory=DuckDBConfig)
    parquet: ParquetConfig = Field(default_factory=ParquetConfig)
    dhan: DhanConfig = Field(default_factory=DhanConfig)


class EntryConfig(_Cfg):
    target_calendar_dte: int = 45
    min_calendar_dte: int = 38
    max_calendar_dte: int = 52
    dte_fallback: str = "nearest_trading_day"
    entry_time_ist: str = "10:00"
    allow_overlapping_positions: bool = False
    max_open_positions: int = 1


class LegsConfig(_Cfg):
    short_ce_delta: float = 0.20
    short_pe_delta: float = -0.20
    long_ce_wing_points: float = 500.0
    long_pe_wing_points: float = 500.0
    strike_step: float = 50.0
    min_delta_tolerance: float = 0.08
    require_positive_volume: bool = False
    min_option_price: float = 0.5


class ExitsConfig(_Cfg):
    profit_target_credit_pct: float = 0.50
    stop_loss_credit_multiple: float = 2.0
    time_exit_calendar_dte: int = 21
    evaluation_mode: EvaluationMode = EvaluationMode.BAR_CLOSE
    exit_check_time_ist: str | None = None


class AdjustmentsConfig(_Cfg):
    enabled: bool = False
    allow_rolling: bool = False
    allow_reentry: bool = False


class PortfolioConfig(_Cfg):
    initial_capital: float = 1_500_000.0
    max_expiry_risk_pct: float = 0.005
    risk_basis: RiskBasis = RiskBasis.EXPIRY_WING_LOSS
    skip_if_one_lot_exceeds_budget: bool = True
    use_available_equity_for_sizing: bool = True
    estimated_margin_pct_of_max_loss: float = 1.0
    fixed_margin_per_lot_buffer: float = 25_000.0


class PricingConfig(_Cfg):
    model: str = "black76"
    risk_free_rate: float = 0.068
    dividend_yield: float = 0.012
    use_put_call_parity_forward: bool = True
    trading_days_per_year: int = 252
    calendar_days_per_year: float = 365.0
    min_iv: float = 0.01
    max_iv: float = 3.00


class StrategyConfig(_Cfg):
    strategy_name: str = "nifty_monthly_ic_45dte_v1"
    version: str = "1.0"
    underlying: str = "NIFTY"
    expiry_type: ExpiryType = ExpiryType.MONTH
    entry: EntryConfig = Field(default_factory=EntryConfig)
    legs: LegsConfig = Field(default_factory=LegsConfig)
    exits: ExitsConfig = Field(default_factory=ExitsConfig)
    adjustments: AdjustmentsConfig = Field(default_factory=AdjustmentsConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)

    @model_validator(mode="after")
    def _check_v1_invariants(self) -> "StrategyConfig":
        if not (0 < self.legs.short_ce_delta < 1):
            raise ValueError("short_ce_delta must be in (0, 1)")
        if not (-1 < self.legs.short_pe_delta < 0):
            raise ValueError("short_pe_delta must be in (-1, 0)")
        if self.legs.long_ce_wing_points <= 0 or self.legs.long_pe_wing_points <= 0:
            raise ValueError("wing widths must be positive")
        if self.exits.profit_target_credit_pct <= 0 or self.exits.profit_target_credit_pct >= 1:
            raise ValueError("profit_target_credit_pct must be in (0, 1)")
        if self.exits.stop_loss_credit_multiple <= 1.0:
            raise ValueError("stop_loss_credit_multiple must exceed 1.0")
        if self.portfolio.max_expiry_risk_pct <= 0 or self.portfolio.max_expiry_risk_pct > 1:
            raise ValueError("max_expiry_risk_pct must be in (0, 1]")
        return self


class BrokerageConfig(_Cfg):
    flat_per_order_inr: float = 20.0


class RateConfig(_Cfg):
    rate: float


class StampDutyConfig(_Cfg):
    buy_rate: float = 0.00003


class STTSchedule(_Cfg):
    effective_from: date
    sell_premium_rate: float
    exercise_intrinsic_rate: float
    note: str = ""


class ExchangeChargeSchedule(_Cfg):
    effective_from: date
    rate: float
    note: str = ""


class SlippageConfig(_Cfg):
    mode: SlippageMode = SlippageMode.TIERED_PCT_PLUS_TICKS
    tick_size: float = 0.05
    fixed_bps: float = 25.0
    fixed_points_per_leg: float = 0.5
    low_premium_threshold: float = 20.0
    low_premium_pct: float = 0.025
    mid_premium_threshold: float = 100.0
    mid_premium_pct: float = 0.010
    high_premium_pct: float = 0.005
    min_slippage_points: float = 0.25
    stop_loss_multiplier: float = 1.5


class ExecutionCostsConfig(_Cfg):
    brokerage: BrokerageConfig = Field(default_factory=BrokerageConfig)
    gst: RateConfig = Field(default_factory=lambda: RateConfig(rate=0.18))
    stamp_duty: StampDutyConfig = Field(default_factory=StampDutyConfig)
    sebi_turnover: RateConfig = Field(default_factory=lambda: RateConfig(rate=0.000001))
    ipft: RateConfig = Field(default_factory=lambda: RateConfig(rate=0.000005))
    stt_schedules: list[STTSchedule]
    exchange_charge_schedules: list[ExchangeChargeSchedule]
    slippage: SlippageConfig = Field(default_factory=SlippageConfig)


class LotSizeSchedule(_Cfg):
    effective_from: date
    lot_size: int
    note: str = ""


class ExpiryWeekdaySchedule(_Cfg):
    effective_from: date
    weekday: int  # 0=Mon, 1=Tue, ..., 3=Thu
    note: str = ""


class MarketSpecsConfig(_Cfg):
    underlying: str = "NIFTY"
    strike_step: int = 50
    tick_size: float = 0.05
    market_open_ist: str = "09:15"
    market_close_ist: str = "15:30"
    lot_size_schedules: list[LotSizeSchedule]
    expiry_weekday_schedules: list[ExpiryWeekdaySchedule]
    holidays: list[date] = Field(default_factory=list)


class WalkForwardConfig(_Cfg):
    mode: str = "expanding"  # expanding | rolling
    train_months: int = 24
    test_months: int = 12
    step_months: int = 12


class OptimizationConfig(_Cfg):
    parameter_grid: dict[str, list[Any]]
    ranking_metric: str = "calmar_like_score"
    min_trades_required: int = 5
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_base_config(path: str | Path = "config/base.yaml") -> BaseConfig:
    return BaseConfig.model_validate(_read_yaml(path))


def load_strategy_config(path: str | Path = "config/strategy_ic_45dte.yaml") -> StrategyConfig:
    return StrategyConfig.model_validate(_read_yaml(path))


def load_execution_costs_config(
    path: str | Path = "config/execution_costs.yaml",
) -> ExecutionCostsConfig:
    return ExecutionCostsConfig.model_validate(_read_yaml(path))


def load_market_specs_config(path: str | Path = "config/market_specs.yaml") -> MarketSpecsConfig:
    return MarketSpecsConfig.model_validate(_read_yaml(path))


def load_optimization_config(path: str | Path = "config/optimization_ic.yaml") -> OptimizationConfig:
    return OptimizationConfig.model_validate(_read_yaml(path))


def config_hash(*configs: BaseModel) -> str:
    payload = [c.model_dump(mode="json") for c in configs]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def apply_dotted_override(cfg: StrategyConfig, overrides: dict[str, Any]) -> StrategyConfig:
    """Return a validated copy of StrategyConfig with dotted-path overrides applied."""
    raw = cfg.model_dump(mode="python")
    for dotted_key, value in overrides.items():
        parts = dotted_key.split(".")
        cursor = raw
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                raise KeyError(f"Invalid override path: {dotted_key}")
            cursor = cursor[part]
        if parts[-1] not in cursor:
            raise KeyError(f"Invalid override leaf key: {dotted_key}")
        cursor[parts[-1]] = value
    return StrategyConfig.model_validate(raw)
