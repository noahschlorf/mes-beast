"""Account state management with Apex Trader Funding trailing drawdown rules.

The Apex 100K trailing drawdown works as follows:
  - Start with $100,000 equity
  - Max trailing drawdown is $3,000
  - The drawdown floor TRAILS the high-water mark:
      floor = high_water_mark - $3,000
  - If equity touches or drops below the floor → BUSTED
  - The floor only moves UP (as equity makes new highs), never down
  - Profit target is $6,000 (equity reaches $106,000)

This module provides pure functions that take an AccountState and return a new
AccountState — no mutation, no side effects.
"""

from datetime import date
from engine.types import (
    AccountState, Position, Fill, OrderSide,
    APEX_STARTING_EQUITY, APEX_MAX_TRAILING_DRAWDOWN,
    APEX_MAX_MES_CONTRACTS, MES_POINT_VALUE,
)
from engine.cost_model import compute_pnl


def create_initial_account() -> AccountState:
    """Create a fresh Apex 100K account."""
    return AccountState(
        equity=APEX_STARTING_EQUITY,
        cash=APEX_STARTING_EQUITY,
        position=Position(),
        high_water_mark=APEX_STARTING_EQUITY,
        current_drawdown=0.0,
        day_pnl=0.0,
        trade_count_today=0,
        total_trade_count=0,
        bar_number=0,
        pending_orders=(),
        is_busted=False,
    )


def apply_fill(account: AccountState, fill: Fill) -> AccountState:
    """
    Update account state after a fill. Returns a new AccountState.

    Handles:
      - Position updates (open, add, reduce, close, reverse)
      - Cash adjustments (realized PnL + commission)
      - Equity recalculation
      - High-water mark and trailing drawdown check
    """
    pos = account.position
    old_qty = pos.quantity  # signed: + long, - short

    # Determine signed fill quantity
    if fill.side == OrderSide.BUY:
        fill_signed = fill.quantity
    else:
        fill_signed = -fill.quantity

    new_qty = old_qty + fill_signed

    # Calculate realized PnL from this fill
    realized_pnl = 0.0

    if old_qty == 0:
        # Opening a new position — no realized PnL
        new_avg_entry = fill.fill_price
    elif (old_qty > 0 and fill_signed > 0) or (old_qty < 0 and fill_signed < 0):
        # Adding to position — average entry updates
        total_cost = pos.avg_entry_price * abs(old_qty) + fill.fill_price * fill.quantity
        new_avg_entry = total_cost / abs(new_qty)
    elif new_qty == 0:
        # Closing entire position
        price_diff = fill.fill_price - pos.avg_entry_price
        if old_qty > 0:
            realized_pnl = price_diff * MES_POINT_VALUE * abs(old_qty)
        else:
            realized_pnl = -price_diff * MES_POINT_VALUE * abs(old_qty)
        new_avg_entry = 0.0
    elif abs(new_qty) < abs(old_qty):
        # Partial close — realize PnL on the closed portion
        closed_qty = fill.quantity
        price_diff = fill.fill_price - pos.avg_entry_price
        if old_qty > 0:
            realized_pnl = price_diff * MES_POINT_VALUE * closed_qty
        else:
            realized_pnl = -price_diff * MES_POINT_VALUE * closed_qty
        new_avg_entry = pos.avg_entry_price  # avg entry unchanged for remaining
    else:
        # Position reversal (e.g., long 2 → short 1)
        # First close old position entirely
        price_diff = fill.fill_price - pos.avg_entry_price
        if old_qty > 0:
            realized_pnl = price_diff * MES_POINT_VALUE * abs(old_qty)
        else:
            realized_pnl = -price_diff * MES_POINT_VALUE * abs(old_qty)
        # New position opens at fill price
        new_avg_entry = fill.fill_price

    # Deduct commission from cash
    new_cash = account.cash + realized_pnl - fill.commission

    # Calculate unrealized PnL on remaining position
    if new_qty != 0:
        unrealized = _compute_unrealized(new_avg_entry, fill.fill_price,
                                         new_qty)
    else:
        unrealized = 0.0

    new_position = Position(
        quantity=new_qty,
        avg_entry_price=new_avg_entry,
        unrealized_pnl=unrealized,
    )

    # Update equity
    new_equity = new_cash + unrealized

    # Update high-water mark (only moves up)
    new_hwm = max(account.high_water_mark, new_equity)

    # Trailing drawdown check
    new_drawdown = new_hwm - new_equity
    is_busted = new_drawdown >= APEX_MAX_TRAILING_DRAWDOWN

    # Trade count (a fill = one side of a trade)
    new_total_trades = account.total_trade_count + 1
    new_day_trades = account.trade_count_today + 1
    new_day_pnl = account.day_pnl + realized_pnl - fill.commission

    return AccountState(
        equity=new_equity,
        cash=new_cash,
        position=new_position,
        high_water_mark=new_hwm,
        current_drawdown=new_drawdown,
        day_pnl=new_day_pnl,
        trade_count_today=new_day_trades,
        total_trade_count=new_total_trades,
        bar_number=account.bar_number,
        pending_orders=account.pending_orders,
        is_busted=is_busted,
    )


def update_unrealized(account: AccountState, current_price: float) -> AccountState:
    """
    Mark-to-market: update unrealized PnL based on current bar's close.
    Also updates equity, drawdown, and bust check.
    """
    pos = account.position
    if pos.quantity == 0:
        new_equity = account.cash
        unrealized = 0.0
    else:
        unrealized = _compute_unrealized(pos.avg_entry_price, current_price,
                                         pos.quantity)
        new_equity = account.cash + unrealized

    new_hwm = max(account.high_water_mark, new_equity)
    new_drawdown = new_hwm - new_equity
    is_busted = new_drawdown >= APEX_MAX_TRAILING_DRAWDOWN

    return account._replace(
        equity=new_equity,
        position=pos._replace(unrealized_pnl=unrealized),
        high_water_mark=new_hwm,
        current_drawdown=new_drawdown,
        is_busted=is_busted,
    )


def reset_daily(account: AccountState) -> AccountState:
    """Reset daily counters at the start of a new trading day."""
    return account._replace(
        day_pnl=0.0,
        trade_count_today=0,
    )


def validate_order_size(account: AccountState, order_quantity: int,
                        order_side: OrderSide) -> bool:
    """Check if an order would exceed the Apex max contract limit."""
    pos = account.position.quantity
    if order_side == OrderSide.BUY:
        new_pos = pos + order_quantity
    else:
        new_pos = pos - order_quantity
    return abs(new_pos) <= APEX_MAX_MES_CONTRACTS


def _compute_unrealized(avg_entry: float, current_price: float,
                        quantity: int) -> float:
    """Compute unrealized PnL for an open position."""
    if quantity > 0:  # long
        return (current_price - avg_entry) * MES_POINT_VALUE * abs(quantity)
    elif quantity < 0:  # short
        return (avg_entry - current_price) * MES_POINT_VALUE * abs(quantity)
    return 0.0
