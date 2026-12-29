from enum import Enum


class OptionType(str, Enum):
    CE = "CE"
    PE = "PE"

    @classmethod
    def from_dhan(cls, value: str) -> "OptionType":
        normalized = value.strip().upper()
        if normalized in {"CALL", "CE", "C"}:
            return cls.CE
        if normalized in {"PUT", "PE", "P"}:
            return cls.PE
        raise ValueError(f"Unsupported option type: {value!r}")


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ExpiryType(str, Enum):
    WEEK = "WEEK"
    MONTH = "MONTH"


class ExitReason(str, Enum):
    PROFIT_TARGET = "PROFIT_TARGET"
    STOP_LOSS = "STOP_LOSS"
    TIME_EXIT = "TIME_EXIT"
    EXPIRY_SETTLEMENT = "EXPIRY_SETTLEMENT"
    DATA_END = "DATA_END"
    MISSING_DATA_FORCE_EXIT = "MISSING_DATA_FORCE_EXIT"


class SkipReason(str, Enum):
    RISK_BUDGET_EXCEEDED_ONE_LOT = "RISK_BUDGET_EXCEEDED_ONE_LOT"
    INSUFFICIENT_CAPITAL_MARGIN = "INSUFFICIENT_CAPITAL_MARGIN"
    MAX_OPEN_POSITIONS = "MAX_OPEN_POSITIONS"
    MISSING_SHORT_STRIKE = "MISSING_SHORT_STRIKE"
    MISSING_LONG_WING = "MISSING_LONG_WING"
    DELTA_TOLERANCE_EXCEEDED = "DELTA_TOLERANCE_EXCEEDED"
    NON_POSITIVE_NET_CREDIT = "NON_POSITIVE_NET_CREDIT"
    STALE_OR_ILLIQUID_BAR = "STALE_OR_ILLIQUID_BAR"
    MISSING_OPTION_CHAIN = "MISSING_OPTION_CHAIN"
    MISSING_SPOT = "MISSING_SPOT"
    INVALID_GREEKS = "INVALID_GREEKS"
    WING_ORDER_INVALID = "WING_ORDER_INVALID"


class EvaluationMode(str, Enum):
    BAR_CLOSE = "bar_close"
    WORST_CASE_OHLC = "worst_case_ohlc"


class RiskBasis(str, Enum):
    EXPIRY_WING_LOSS = "expiry_wing_loss"
    STOP_LOSS_RISK = "stop_loss_risk"


class SlippageMode(str, Enum):
    ZERO = "zero"
    FIXED_BPS = "fixed_bps"
    FIXED_POINTS = "fixed_points"
    TIERED_PCT_PLUS_TICKS = "tiered_pct_plus_ticks"


class JobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    EMPTY = "EMPTY"
