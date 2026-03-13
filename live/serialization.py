"""Serialization for account state and strategy state.

Handles converting NamedTuple-based engine types to/from JSON-safe dicts.
Supports the get_state()/set_state() protocol for self-describing strategies.
"""

from enum import Enum

from engine.types import (
    AccountState, Position,
    APEX_STARTING_EQUITY,
)


def account_to_dict(account: AccountState) -> dict:
    """Serialize AccountState to a JSON-safe dict."""
    return {
        "equity": account.equity,
        "cash": account.cash,
        "position": {
            "quantity": account.position.quantity,
            "avg_entry_price": account.position.avg_entry_price,
            "unrealized_pnl": account.position.unrealized_pnl,
        },
        "high_water_mark": account.high_water_mark,
        "current_drawdown": account.current_drawdown,
        "day_pnl": account.day_pnl,
        "trade_count_today": account.trade_count_today,
        "total_trade_count": account.total_trade_count,
        "bar_number": account.bar_number,
        "is_busted": account.is_busted,
    }


def dict_to_account(d: dict) -> AccountState:
    """Deserialize a dict back to AccountState."""
    pos = d.get("position", {})
    return AccountState(
        equity=d.get("equity", APEX_STARTING_EQUITY),
        cash=d.get("cash", APEX_STARTING_EQUITY),
        position=Position(
            quantity=pos.get("quantity", 0),
            avg_entry_price=pos.get("avg_entry_price", 0.0),
            unrealized_pnl=pos.get("unrealized_pnl", 0.0),
        ),
        high_water_mark=d.get("high_water_mark", APEX_STARTING_EQUITY),
        current_drawdown=d.get("current_drawdown", 0.0),
        day_pnl=d.get("day_pnl", 0.0),
        trade_count_today=d.get("trade_count_today", 0),
        total_trade_count=d.get("total_trade_count", 0),
        bar_number=d.get("bar_number", 0),
        pending_orders=(),
        is_busted=d.get("is_busted", False),
    )


def strategy_to_dict(strategy) -> dict:
    """Serialize strategy state using get_state() protocol or attribute scan."""
    if hasattr(strategy, "get_state") and callable(strategy.get_state):
        return strategy.get_state()

    # Fallback: scan public attributes that are JSON-serializable
    state = {}
    for key in dir(strategy):
        if key.startswith("_"):
            continue
        val = getattr(strategy, key)
        if callable(val):
            continue
        if isinstance(val, (str, int, float, bool, type(None), list, dict)):
            state[key] = val
        elif isinstance(val, Enum):
            state[key] = val.value
    return state


def restore_strategy_state(strategy, state: dict) -> None:
    """Restore strategy state using set_state() protocol or attribute scan."""
    if hasattr(strategy, "set_state") and callable(strategy.set_state):
        strategy.set_state(state)
        return

    # Fallback: set attributes directly
    for key, val in state.items():
        if hasattr(strategy, key) and not key.startswith("_"):
            try:
                setattr(strategy, key, val)
            except (AttributeError, TypeError):
                pass


def trade_to_dict(trade) -> dict:
    """Convert a Trade NamedTuple to a JSON-safe dict."""
    return {
        "entry_time": trade.entry_time.isoformat(),
        "exit_time": trade.exit_time.isoformat(),
        "side": trade.side.value if isinstance(trade.side, Enum) else str(trade.side),
        "quantity": trade.quantity,
        "entry_price": trade.entry_price,
        "exit_price": trade.exit_price,
        "gross_pnl": trade.gross_pnl,
        "commission": trade.commission,
        "net_pnl": trade.net_pnl,
        "entry_tag": trade.entry_tag,
        "exit_tag": trade.exit_tag,
        "bars_held": trade.bars_held,
    }
