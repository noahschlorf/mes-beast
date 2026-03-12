"""Core data types for the backtesting engine.

All types are NamedTuples — immutable, lightweight, and impossible to accidentally
mutate from strategy code. This is a deliberate anti-cheating design choice.
"""

from datetime import datetime, date
from enum import Enum
from typing import NamedTuple, Optional


# ── Enums ──────────────────────────────────────────────────────────────────────

class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class FillReason(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"
    FORCE_CLOSE = "FORCE_CLOSE"  # 15:55 ET forced exit


# ── Market Data ────────────────────────────────────────────────────────────────

class Bar(NamedTuple):
    """A single 1-minute OHLCV bar. Frozen — strategy cannot mutate it."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: float
    bar_count: int  # number of ticks/trades in this bar (from Polygon)


# ── Orders ─────────────────────────────────────────────────────────────────────

class Order(NamedTuple):
    """An order submitted by the strategy. Immutable."""
    side: OrderSide
    order_type: OrderType
    quantity: int  # always positive, side determines direction
    limit_price: Optional[float] = None   # required for LIMIT, STOP_LIMIT
    stop_price: Optional[float] = None    # required for STOP, STOP_LIMIT
    tag: str = ""                         # strategy can label orders for tracking
    oco_group: Optional[str] = None       # one-cancels-other group ID


# ── Fills ──────────────────────────────────────────────────────────────────────

class Fill(NamedTuple):
    """A completed fill. Returned to strategy via on_fill callback."""
    timestamp: datetime
    side: OrderSide
    quantity: int
    fill_price: float
    commission: float
    slippage: float
    reason: FillReason
    tag: str


# ── Position ───────────────────────────────────────────────────────────────────

class Position(NamedTuple):
    """Current open position. Positive = long, negative = short, zero = flat."""
    quantity: int = 0          # signed: +long, -short
    avg_entry_price: float = 0.0
    unrealized_pnl: float = 0.0


# ── Account State ──────────────────────────────────────────────────────────────

class AccountState(NamedTuple):
    """
    Full account snapshot passed to strategy.on_bar().
    Immutable — strategy can read but never modify.
    """
    equity: float                    # cash + unrealized PnL
    cash: float                      # realized cash balance
    position: Position               # current position
    high_water_mark: float           # highest equity seen (for trailing DD)
    current_drawdown: float          # HWM - current equity
    day_pnl: float                   # PnL accumulated today
    trade_count_today: int           # trades executed today
    total_trade_count: int           # all-time trade count
    bar_number: int                  # monotonically increasing bar counter
    pending_orders: tuple            # tuple of Order objects awaiting fill
    is_busted: bool = False          # True if Apex drawdown limit breached


# ── Trade Record ───────────────────────────────────────────────────────────────

class Trade(NamedTuple):
    """A completed round-trip trade (entry + exit)."""
    entry_time: datetime
    exit_time: datetime
    side: OrderSide
    quantity: int
    entry_price: float
    exit_price: float
    gross_pnl: float         # before commission
    commission: float         # total commission (entry + exit)
    net_pnl: float           # gross_pnl - commission
    entry_tag: str
    exit_tag: str
    bars_held: int            # how many bars between entry and exit


# ── Backtest Result ────────────────────────────────────────────────────────────

class DailyPnL(NamedTuple):
    """PnL for a single calendar date (includes zero-trade days)."""
    date: date
    pnl: float
    trade_count: int


class BacktestResult(NamedTuple):
    """Complete output of a backtest run."""
    trades: list          # list[Trade]
    daily_pnls: list      # list[DailyPnL]
    final_equity: float
    peak_equity: float
    max_drawdown: float
    is_busted: bool       # True if hit Apex trailing DD limit
    bust_bar: Optional[int]  # bar number where bust occurred
    total_bars: int
    total_commission: float


# ── Contract Constants ─────────────────────────────────────────────────────────

# MES (Micro E-mini S&P 500)
MES_TICK_SIZE = 0.25
MES_TICK_VALUE = 1.25
MES_POINT_VALUE = 5.00
MES_COMMISSION_PER_SIDE = 0.62

# ES (E-mini S&P 500) — for reference, but we default to MES
ES_TICK_SIZE = 0.25
ES_TICK_VALUE = 12.50
ES_POINT_VALUE = 50.00
ES_COMMISSION_PER_SIDE = 1.24

# Apex Trader Funding 100K Account Rules
APEX_STARTING_EQUITY = 100_000.0
APEX_PROFIT_TARGET = 6_000.0
APEX_MAX_TRAILING_DRAWDOWN = 3_000.0
APEX_MAX_MES_CONTRACTS = 10
APEX_MAX_ES_CONTRACTS = 2
APEX_FORCE_CLOSE_TIME_ET = (15, 55)  # 3:55 PM ET
