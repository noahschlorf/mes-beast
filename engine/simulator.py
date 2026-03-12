"""Event-driven backtesting simulator.

This is the main engine loop. It feeds bars one at a time to the strategy,
processes orders, tracks account state, and enforces Apex rules.

Anti-cheating measures:
  1. AST-based import validation — blocks dangerous imports before execution
  2. One bar at a time — strategy never sees future data
  3. Next-bar execution — orders from bar[i] fill on bar[i+1]
  4. Force close at 15:55 ET — no overnight position holds
  5. Immutable Bar/AccountState — strategy cannot modify engine state
"""

import ast
import importlib.util
import sys
from datetime import time, date as date_type
from pathlib import Path
from typing import Optional

from engine.types import (
    Bar, Order, Fill, Trade, DailyPnL, BacktestResult, AccountState,
    OrderSide, OrderType, FillReason,
    APEX_FORCE_CLOSE_TIME_ET, APEX_MAX_MES_CONTRACTS,
)
from engine.orders import match_orders, validate_order
from engine.account import (
    create_initial_account, apply_fill, update_unrealized, reset_daily,
    validate_order_size,
)
from engine.cost_model import compute_slippage_ticks, apply_slippage, compute_commission


# ── AST Import Validation ──────────────────────────────────────────────────────

FORBIDDEN_MODULES = {
    # File system access
    "os", "os.path", "pathlib", "shutil", "glob", "fnmatch", "tempfile",
    # Process / system
    "sys", "subprocess", "multiprocessing", "threading", "signal",
    # Network
    "requests", "urllib", "urllib.request", "http", "http.client",
    "socket", "ssl", "ftplib", "smtplib",
    # Serialization (could load external data)
    "pickle", "shelve", "marshal",
    # Data libraries (could read external files)
    "pandas", "polars", "dask", "vaex",
    # Code execution
    "exec", "eval", "compile", "code", "codeop",
    # Import manipulation
    "importlib", "pkgutil",
}

ALLOWED_MODULES = {
    "math", "statistics", "collections", "dataclasses", "typing",
    "datetime", "enum", "functools", "itertools", "operator",
    "abc", "numbers", "decimal", "fractions", "random",
    "copy", "heapq", "bisect",
    # Allow engine types (strategy needs Bar, Order, etc.)
    "engine", "engine.types",
    # Allow strategy modules
    "strategies", "strategies.base", "strategies.indicators",
}


def validate_strategy_imports(strategy_path: str) -> tuple[bool, list[str]]:
    """
    Parse strategy file's AST and check all imports against whitelist.

    Returns (is_valid, list_of_violations).
    """
    with open(strategy_path, "r") as f:
        source = f.read()

    try:
        tree = ast.parse(source, filename=strategy_path)
    except SyntaxError as e:
        return False, [f"SyntaxError: {e}"]

    violations = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = alias.name.split(".")[0]
                if module in FORBIDDEN_MODULES or alias.name in FORBIDDEN_MODULES:
                    violations.append(f"Forbidden import: {alias.name}")
                elif module not in ALLOWED_MODULES and alias.name not in ALLOWED_MODULES:
                    violations.append(f"Unknown import: {alias.name} (not in allowed list)")

        elif isinstance(node, ast.ImportFrom):
            if node.module:
                module = node.module.split(".")[0]
                if module in FORBIDDEN_MODULES or node.module in FORBIDDEN_MODULES:
                    violations.append(f"Forbidden from-import: {node.module}")
                elif module not in ALLOWED_MODULES and node.module not in ALLOWED_MODULES:
                    violations.append(f"Unknown from-import: {node.module} (not in allowed list)")

        # Also check for dangerous builtins used as function calls
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in ("exec", "eval", "compile", "__import__"):
                    violations.append(f"Forbidden builtin call: {node.func.id}()")

    return len(violations) == 0, violations


def load_strategy(strategy_path: str):
    """
    Dynamically load a strategy module and return an instance of its Strategy class.
    """
    spec = importlib.util.spec_from_file_location("strategy_module", strategy_path)
    module = importlib.util.module_from_spec(spec)

    # Make engine.types available to the strategy
    if "engine" not in sys.modules:
        engine_init = Path(__file__).parent / "__init__.py"
        engine_spec = importlib.util.spec_from_file_location("engine", engine_init)
        engine_mod = importlib.util.module_from_spec(engine_spec)
        sys.modules["engine"] = engine_mod

    types_path = Path(__file__).parent / "types.py"
    types_spec = importlib.util.spec_from_file_location("engine.types", types_path)
    types_mod = importlib.util.module_from_spec(types_spec)
    types_spec.loader.exec_module(types_mod)
    sys.modules["engine.types"] = types_mod

    spec.loader.exec_module(module)

    if not hasattr(module, "Strategy"):
        raise ValueError(f"Strategy file {strategy_path} must define a 'Strategy' class")

    return module.Strategy()


# ── Main Simulator ─────────────────────────────────────────────────────────────

FORCE_CLOSE_TIME = time(*APEX_FORCE_CLOSE_TIME_ET)


def run_backtest(bars: list[Bar], strategy_path: str = None,
                 strategy=None, validate_imports: bool = True) -> BacktestResult:
    """
    Run a full backtest simulation.

    Args:
        bars: list of Bar objects, chronologically ordered
        strategy_path: path to strategy.py file (optional if strategy provided)
        strategy: pre-instantiated strategy object (optional if strategy_path provided)
        validate_imports: if True, AST-validate imports before running

    Returns:
        BacktestResult with trades, daily PnLs, and summary statistics
    """
    # ── Validate and load strategy ──
    if strategy is not None:
        # Strategy object passed directly — skip AST validation
        pass
    elif strategy_path is not None:
        if validate_imports:
            is_valid, violations = validate_strategy_imports(strategy_path)
            if not is_valid:
                raise ImportError(
                    f"Strategy failed import validation:\n"
                    + "\n".join(f"  - {v}" for v in violations)
                )
        strategy = load_strategy(strategy_path)
    else:
        raise ValueError("Either strategy or strategy_path must be provided")

    # ── Initialize state ──
    account = create_initial_account()
    pending_orders: list[Order] = []
    trades: list[Trade] = []
    daily_pnls: list[DailyPnL] = []

    # Track open trades for round-trip matching
    open_entries: list[Fill] = []  # FIFO queue of entry fills
    entry_bar_numbers: dict[str, int] = {}  # tag -> bar number of entry

    current_date: Optional[date_type] = None
    day_trade_count = 0
    bar_number = 0
    peak_equity = account.equity

    for bar in bars:
        bar_date = bar.timestamp.date()

        # ── New day handling ──
        if current_date is None or bar_date != current_date:
            # Log previous day's PnL
            if current_date is not None:
                daily_pnls.append(DailyPnL(
                    date=current_date,
                    pnl=account.day_pnl,
                    trade_count=account.trade_count_today,
                ))

            current_date = bar_date
            account = reset_daily(account)
            day_trade_count = 0

            # Notify strategy of new day
            if hasattr(strategy, "on_day_start"):
                strategy.on_day_start(bar_date)

        # ── Update bar counter ──
        bar_number += 1
        account = account._replace(bar_number=bar_number)

        # ── Process pending orders against this bar ──
        if pending_orders:
            fills, remaining = match_orders(pending_orders, bar)
            pending_orders = remaining

            for fill in fills:
                account = apply_fill(account, fill)
                day_trade_count += 1

                # Track round-trip trades
                _record_trade(fill, open_entries, trades, bar_number,
                              entry_bar_numbers)

                # Notify strategy
                if hasattr(strategy, "on_fill"):
                    strategy.on_fill(fill)

        # ── Check bust ──
        if account.is_busted:
            break

        # ── Mark-to-market on current bar ──
        account = update_unrealized(account, bar.close)
        peak_equity = max(peak_equity, account.equity)

        # ── Check bust after MTM ──
        if account.is_busted:
            break

        # ── Force close at 15:55 ET ──
        bar_time = bar.timestamp.time()
        if bar_time >= FORCE_CLOSE_TIME and account.position.quantity != 0:
            force_fill = _create_force_close(account, bar)
            account = apply_fill(account, force_fill)
            _record_trade(force_fill, open_entries, trades, bar_number,
                          entry_bar_numbers)
            if hasattr(strategy, "on_fill"):
                strategy.on_fill(force_fill)
            # Cancel all pending orders at end of day
            pending_orders = []
            continue

        # ── Get new orders from strategy ──
        # Update pending_orders in account state so strategy can see them
        account = account._replace(pending_orders=tuple(pending_orders))

        try:
            new_orders = strategy.on_bar(bar, account)
        except Exception as e:
            # Strategy error — log and skip this bar
            print(f"Strategy error on bar {bar_number}: {e}")
            new_orders = []

        if new_orders is None:
            new_orders = []

        # ── Normalize, validate, and queue new orders ──
        for order in new_orders:
            # Normalize enums (strategy module may have separate enum objects)
            order = _normalize_order(order)

            is_valid, error = validate_order(order)
            if not is_valid:
                continue

            # Check position limits
            if not validate_order_size(account, order.quantity, order.side):
                continue

            pending_orders.append(order)

    # ── Log final day's PnL ──
    if current_date is not None:
        daily_pnls.append(DailyPnL(
            date=current_date,
            pnl=account.day_pnl,
            trade_count=account.trade_count_today,
        ))

    # ── End-of-day notification ──
    if hasattr(strategy, "on_day_end") and current_date is not None:
        strategy.on_day_end(current_date)

    # ── Force close any remaining position ──
    if account.position.quantity != 0 and bars:
        last_bar = bars[-1]
        force_fill = _create_force_close(account, last_bar)
        account = apply_fill(account, force_fill)
        _record_trade(force_fill, open_entries, trades, bar_number,
                      entry_bar_numbers)

    # ── Fill in zero-trade days ──
    daily_pnls = _fill_zero_days(daily_pnls)

    total_commission = sum(t.commission for t in trades)

    return BacktestResult(
        trades=trades,
        daily_pnls=daily_pnls,
        final_equity=account.equity,
        peak_equity=peak_equity,
        max_drawdown=peak_equity - account.equity if account.is_busted
                     else max(0, peak_equity - min(
                         account.equity,
                         min((account.high_water_mark - account.current_drawdown,
                              account.equity))
                     )),
        is_busted=account.is_busted,
        bust_bar=bar_number if account.is_busted else None,
        total_bars=bar_number,
        total_commission=total_commission,
    )


# ── Helper Functions ───────────────────────────────────────────────────────────

def _normalize_order(order) -> Order:
    """
    Normalize an order from the strategy module to use engine-native enums.

    When strategy.py is dynamically loaded, its enum instances may be different
    Python objects from engine.types enums. This function converts by value.
    """
    # Convert side
    side_val = order.side.value if hasattr(order.side, 'value') else str(order.side)
    side = OrderSide(side_val)

    # Convert order type
    otype_val = order.order_type.value if hasattr(order.order_type, 'value') else str(order.order_type)
    otype = OrderType(otype_val)

    return Order(
        side=side,
        order_type=otype,
        quantity=order.quantity,
        limit_price=order.limit_price,
        stop_price=order.stop_price,
        tag=order.tag if hasattr(order, 'tag') else "",
        oco_group=order.oco_group if hasattr(order, 'oco_group') else None,
    )


def _create_force_close(account: AccountState, bar: Bar) -> Fill:
    """Create a forced close fill at bar close + adverse slippage."""
    pos = account.position
    # Close direction is opposite of position
    if pos.quantity > 0:
        close_side = OrderSide.SELL
    else:
        close_side = OrderSide.BUY

    qty = abs(pos.quantity)
    slippage_ticks = compute_slippage_ticks(bar, qty)
    fill_price = apply_slippage(bar.close, close_side, slippage_ticks)
    commission = compute_commission(qty)

    return Fill(
        timestamp=bar.timestamp,
        side=close_side,
        quantity=qty,
        fill_price=fill_price,
        commission=commission,
        slippage=abs(fill_price - bar.close) * 5.0 * qty,
        reason=FillReason.FORCE_CLOSE,
        tag="force_close",
    )


def _record_trade(fill: Fill, open_entries: list[Fill], trades: list[Trade],
                   bar_number: int, entry_bar_numbers: dict) -> None:
    """
    Match fills into round-trip trades using FIFO.

    If the fill opens a new position or adds to existing, push to open_entries.
    If it reduces/closes, pop from open_entries and create Trade records.
    """
    if not open_entries:
        # First fill — this is an entry
        open_entries.append(fill)
        entry_bar_numbers[fill.tag] = bar_number
        return

    # Check if this fill is in the same direction as open entries
    last_entry = open_entries[-1]
    if fill.side == last_entry.side:
        # Same direction — adding to position
        open_entries.append(fill)
        entry_bar_numbers[fill.tag] = bar_number
        return

    # Opposite direction — closing position(s)
    remaining_qty = fill.quantity

    while remaining_qty > 0 and open_entries:
        entry = open_entries[0]

        if entry.quantity <= remaining_qty:
            # Fully close this entry
            open_entries.pop(0)
            closed_qty = entry.quantity
            remaining_qty -= closed_qty
        else:
            # Partially close — reduce the entry
            closed_qty = remaining_qty
            reduced = Fill(
                timestamp=entry.timestamp,
                side=entry.side,
                quantity=entry.quantity - closed_qty,
                fill_price=entry.fill_price,
                commission=0.0,  # commission already counted
                slippage=0.0,
                reason=entry.reason,
                tag=entry.tag,
            )
            open_entries[0] = reduced
            remaining_qty = 0

        # Compute PnL for this round-trip
        from engine.cost_model import MES_POINT_VALUE
        if entry.side == OrderSide.BUY:
            gross_pnl = (fill.fill_price - entry.fill_price) * MES_POINT_VALUE * closed_qty
        else:
            gross_pnl = (entry.fill_price - fill.fill_price) * MES_POINT_VALUE * closed_qty

        # Proportional commission
        entry_commission = entry.commission * (closed_qty / max(1, entry.quantity + closed_qty))
        exit_commission = fill.commission * (closed_qty / max(1, fill.quantity))
        total_commission = entry_commission + exit_commission

        entry_bar = entry_bar_numbers.get(entry.tag, 0)
        trades.append(Trade(
            entry_time=entry.timestamp,
            exit_time=fill.timestamp,
            side=entry.side,
            quantity=closed_qty,
            entry_price=entry.fill_price,
            exit_price=fill.fill_price,
            gross_pnl=gross_pnl,
            commission=total_commission,
            net_pnl=gross_pnl - total_commission,
            entry_tag=entry.tag,
            exit_tag=fill.tag,
            bars_held=bar_number - entry_bar,
        ))

    # If there's remaining quantity, it's a new position in the opposite direction
    if remaining_qty > 0:
        new_entry = Fill(
            timestamp=fill.timestamp,
            side=fill.side,
            quantity=remaining_qty,
            fill_price=fill.fill_price,
            commission=0.0,
            slippage=0.0,
            reason=fill.reason,
            tag=fill.tag,
        )
        open_entries.append(new_entry)
        entry_bar_numbers[fill.tag] = bar_number


def _fill_zero_days(daily_pnls: list[DailyPnL]) -> list[DailyPnL]:
    """
    Fill in zero-PnL entries for calendar days with no trades.

    This is critical for honest daily Sharpe calculation. Without zero days,
    a strategy that trades rarely looks artificially good because its
    denominator (number of days) is too small.
    """
    if not daily_pnls:
        return daily_pnls

    from datetime import timedelta

    result = []
    sorted_pnls = sorted(daily_pnls, key=lambda d: d.date)

    current = sorted_pnls[0].date
    end = sorted_pnls[-1].date
    pnl_by_date = {d.date: d for d in sorted_pnls}

    while current <= end:
        # Only add weekdays (Mon=0 through Fri=4)
        if current.weekday() < 5:
            if current in pnl_by_date:
                result.append(pnl_by_date[current])
            else:
                result.append(DailyPnL(date=current, pnl=0.0, trade_count=0))
        current += timedelta(days=1)

    return result
