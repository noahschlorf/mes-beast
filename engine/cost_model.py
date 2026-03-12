"""Volume-aware transaction cost model for MES/ES futures.

Models three sources of execution cost:
  1. Commission — fixed per side per contract
  2. Base slippage — minimum 1 tick adverse fill
  3. Market impact — extra slippage when order size is large relative to bar volume

The model also adjusts for time-of-day liquidity patterns:
  - Open (9:30-9:35 ET): wider spreads → 1.5x slippage
  - Close (15:50-16:00 ET): end-of-day rush → 1.3x slippage
  - Low-volume bars: extra penalty when volume < 50
"""

from datetime import time
from engine.types import (
    Bar, OrderSide,
    MES_TICK_SIZE, MES_TICK_VALUE, MES_POINT_VALUE, MES_COMMISSION_PER_SIDE,
)


# ── Configuration ──────────────────────────────────────────────────────────────

TICK_SIZE = MES_TICK_SIZE            # 0.25 points
TICK_VALUE = MES_TICK_VALUE          # $1.25 per tick
POINT_VALUE = MES_POINT_VALUE        # $5.00 per point
COMMISSION_PER_SIDE = MES_COMMISSION_PER_SIDE  # $0.62

# Slippage parameters
BASE_SLIPPAGE_TICKS = 1              # minimum 1 tick adverse slippage
VOLUME_IMPACT_THRESHOLD = 0.01       # extra slip when order > 1% of bar volume
VOLUME_IMPACT_MULTIPLIER = 2.0       # extra ticks per 1% over threshold
LOW_VOLUME_THRESHOLD = 50            # bars with fewer ticks/trades
LOW_VOLUME_PENALTY_TICKS = 1         # extra tick penalty for low-volume bars

# Time-of-day multipliers (ET)
OPEN_START = time(9, 30)
OPEN_END = time(9, 35)
OPEN_MULTIPLIER = 1.5

CLOSE_START = time(15, 50)
CLOSE_END = time(16, 0)
CLOSE_MULTIPLIER = 1.3


def compute_slippage_ticks(bar: Bar, quantity: int) -> float:
    """
    Compute total slippage in ticks for an order on this bar.

    Returns a non-negative float representing adverse slippage in ticks.
    The caller applies this in the correct direction based on order side.
    """
    ticks = float(BASE_SLIPPAGE_TICKS)

    # Volume impact: extra slippage when order is large relative to bar
    if bar.volume > 0:
        volume_ratio = quantity / bar.volume
        if volume_ratio > VOLUME_IMPACT_THRESHOLD:
            excess_pct = (volume_ratio - VOLUME_IMPACT_THRESHOLD) * 100
            ticks += excess_pct * VOLUME_IMPACT_MULTIPLIER
    else:
        # Zero-volume bar — treat as extremely illiquid
        ticks += 3.0

    # Low-volume bar penalty
    if bar.bar_count < LOW_VOLUME_THRESHOLD:
        ticks += LOW_VOLUME_PENALTY_TICKS

    # Time-of-day adjustment
    bar_time = bar.timestamp.time()
    if OPEN_START <= bar_time < OPEN_END:
        ticks *= OPEN_MULTIPLIER
    elif CLOSE_START <= bar_time <= CLOSE_END:
        ticks *= CLOSE_MULTIPLIER

    return ticks


def apply_slippage(price: float, side: OrderSide, slippage_ticks: float) -> float:
    """
    Apply adverse slippage to a fill price.

    BUY orders slip UP (pay more), SELL orders slip DOWN (receive less).
    Result is rounded to the nearest tick.
    """
    if side == OrderSide.BUY:
        slipped = price + slippage_ticks * TICK_SIZE
    else:
        slipped = price - slippage_ticks * TICK_SIZE

    # Round to nearest tick
    slipped = round(slipped / TICK_SIZE) * TICK_SIZE
    return slipped


def compute_commission(quantity: int) -> float:
    """Total commission for one side (entry or exit) of a trade."""
    return COMMISSION_PER_SIDE * quantity


def compute_pnl(entry_price: float, exit_price: float, quantity: int,
                side: OrderSide) -> float:
    """
    Compute gross PnL (before commission) for a round-trip trade.

    Args:
        entry_price: filled entry price (after slippage)
        exit_price: filled exit price (after slippage)
        quantity: number of contracts (always positive)
        side: BUY (long) or SELL (short) for the entry
    """
    if side == OrderSide.BUY:
        return (exit_price - entry_price) * POINT_VALUE * quantity
    else:
        return (entry_price - exit_price) * POINT_VALUE * quantity
