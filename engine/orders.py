"""Order matching engine for MES futures.

Key design principles for honest execution:
  1. Orders submitted on bar[i] are matched against bar[i+1] — no same-bar entry
  2. Market orders fill at next bar's OPEN + slippage (not close)
  3. Limit orders fill at the limit price IF the bar's range crosses it
  4. Stop orders trigger when bar trades through, fill at stop + adverse slippage
  5. Stop-limit: stop triggers first, then limit must be reachable in same bar
  6. OCO groups: when one order fills, all others in the group are cancelled

"Crosses" means strict inequality — touching the exact price is not enough.
This is conservative and avoids optimistic fills on illiquid bars.
"""

from typing import Optional
from engine.types import (
    Bar, Order, Fill, OrderSide, OrderType, FillReason,
    MES_TICK_SIZE,
)
from engine.cost_model import (
    compute_slippage_ticks, apply_slippage, compute_commission,
)


def match_orders(pending_orders: list[Order], bar: Bar) -> tuple[list[Fill], list[Order]]:
    """
    Match pending orders against the current bar.

    Returns:
        fills: list of Fill objects for orders that executed
        remaining: list of Order objects still pending

    Processing order matters for stops: stops are checked first (worst-case
    scenario), then limits. This prevents a limit from filling when a stop
    should have triggered first.
    """
    fills = []
    remaining = []
    filled_oco_groups: set[str] = set()

    # Sort: stops first, then limits, then market
    # This ensures protective stops trigger before profit targets in same bar
    # Use .value for comparison because dynamically loaded strategy may have
    # different enum object identity
    priority = {
        "STOP": 0,
        "STOP_LIMIT": 1,
        "MARKET": 2,
        "LIMIT": 3,
    }
    sorted_orders = sorted(pending_orders,
                           key=lambda o: priority.get(o.order_type.value, 99))

    for order in sorted_orders:
        # Skip if OCO group already had a fill
        if order.oco_group and order.oco_group in filled_oco_groups:
            continue

        fill = _try_fill(order, bar)

        if fill is not None:
            fills.append(fill)
            if order.oco_group:
                filled_oco_groups.add(order.oco_group)
        else:
            remaining.append(order)

    # Remove remaining orders from filled OCO groups
    remaining = [o for o in remaining
                 if not (o.oco_group and o.oco_group in filled_oco_groups)]

    return fills, remaining


def _try_fill(order: Order, bar: Bar) -> Optional[Fill]:
    """Attempt to fill a single order against the current bar."""
    otype = order.order_type.value  # use .value for cross-module enum compat
    if otype == "MARKET":
        return _fill_market(order, bar)
    elif otype == "LIMIT":
        return _fill_limit(order, bar)
    elif otype == "STOP":
        return _fill_stop(order, bar)
    elif otype == "STOP_LIMIT":
        return _fill_stop_limit(order, bar)
    return None


def _fill_market(order: Order, bar: Bar) -> Fill:
    """
    Market order: fills at bar open + slippage.

    Always fills — market orders are guaranteed execution (at a cost).
    """
    slippage_ticks = compute_slippage_ticks(bar, order.quantity)
    fill_price = apply_slippage(bar.open, order.side, slippage_ticks)
    commission = compute_commission(order.quantity)
    slippage_dollars = abs(fill_price - bar.open) * 5.0 * order.quantity  # MES point value

    return Fill(
        timestamp=bar.timestamp,
        side=order.side,
        quantity=order.quantity,
        fill_price=fill_price,
        commission=commission,
        slippage=slippage_dollars,
        reason=FillReason.MARKET,
        tag=order.tag,
    )


def _fill_limit(order: Order, bar: Bar) -> Optional[Fill]:
    """
    Limit order: fills at limit price if bar's range strictly crosses it.

    BUY limit: fill if bar.low < limit_price (bar traded below our bid)
    SELL limit: fill if bar.high > limit_price (bar traded above our ask)

    No slippage on limit orders — you get your price or nothing.
    Commission still applies.
    """
    if order.limit_price is None:
        return None

    filled = False
    if order.side == OrderSide.BUY:
        # Buy limit: price must go below our limit
        if bar.low < order.limit_price:
            filled = True
    else:
        # Sell limit: price must go above our limit
        if bar.high > order.limit_price:
            filled = True

    if not filled:
        return None

    commission = compute_commission(order.quantity)
    return Fill(
        timestamp=bar.timestamp,
        side=order.side,
        quantity=order.quantity,
        fill_price=order.limit_price,
        commission=commission,
        slippage=0.0,
        reason=FillReason.LIMIT,
        tag=order.tag,
    )


def _fill_stop(order: Order, bar: Bar) -> Optional[Fill]:
    """
    Stop order: triggers when bar trades through the stop level.

    BUY stop: triggers if bar.high > stop_price (breakout above)
    SELL stop: triggers if bar.low < stop_price (breakdown below)

    When triggered, fills at stop_price + adverse slippage.
    This models the real-world gap between trigger and execution.

    Special case: if the bar gaps past the stop (open is already past stop),
    fill at the bar open + slippage (gap fill — worse than stop price).
    """
    if order.stop_price is None:
        return None

    triggered = False
    gap_fill = False

    if order.side == OrderSide.BUY:
        if bar.open > order.stop_price:
            # Gapped past stop — fill at open
            triggered = True
            gap_fill = True
        elif bar.high > order.stop_price:
            triggered = True
    else:  # SELL stop
        if bar.open < order.stop_price:
            triggered = True
            gap_fill = True
        elif bar.low < order.stop_price:
            triggered = True

    if not triggered:
        return None

    # Determine base fill price
    if gap_fill:
        base_price = bar.open
    else:
        base_price = order.stop_price

    # Apply adverse slippage
    slippage_ticks = compute_slippage_ticks(bar, order.quantity)
    fill_price = apply_slippage(base_price, order.side, slippage_ticks)
    commission = compute_commission(order.quantity)
    slippage_dollars = abs(fill_price - base_price) * 5.0 * order.quantity

    return Fill(
        timestamp=bar.timestamp,
        side=order.side,
        quantity=order.quantity,
        fill_price=fill_price,
        commission=commission,
        slippage=slippage_dollars,
        reason=FillReason.STOP,
        tag=order.tag,
    )


def _fill_stop_limit(order: Order, bar: Bar) -> Optional[Fill]:
    """
    Stop-limit order: stop triggers first, then limit must be reachable.

    BUY stop-limit: stop triggers if bar.high > stop_price,
                    then fills IF bar also goes back down to limit_price
    SELL stop-limit: stop triggers if bar.low < stop_price,
                     then fills IF bar also goes back up to limit_price

    In practice, for 1-minute bars, if the stop triggers AND the limit
    is within the bar's range, we fill at the limit price.

    If the stop triggers but the limit is NOT reachable in this bar,
    the order converts to a plain limit order for subsequent bars.
    For simplicity, we just keep it pending (conservative approach).
    """
    if order.stop_price is None or order.limit_price is None:
        return None

    # Check if stop triggers
    stop_triggered = False
    if order.side == OrderSide.BUY:
        if bar.high > order.stop_price or bar.open > order.stop_price:
            stop_triggered = True
    else:
        if bar.low < order.stop_price or bar.open < order.stop_price:
            stop_triggered = True

    if not stop_triggered:
        return None

    # Stop triggered — now check if limit is reachable
    limit_reachable = False
    if order.side == OrderSide.BUY:
        # After stop triggers upward, can we buy at our limit?
        if bar.low <= order.limit_price:
            limit_reachable = True
    else:
        if bar.high >= order.limit_price:
            limit_reachable = True

    if not limit_reachable:
        return None

    # Both conditions met — fill at limit price
    commission = compute_commission(order.quantity)
    return Fill(
        timestamp=bar.timestamp,
        side=order.side,
        quantity=order.quantity,
        fill_price=order.limit_price,
        commission=commission,
        slippage=0.0,
        reason=FillReason.STOP_LIMIT,
        tag=order.tag,
    )


def create_bracket_order(side: OrderSide, quantity: int,
                         target_price: float, stop_price: float,
                         oco_group: str) -> list[Order]:
    """
    Create a bracket order: limit target + stop loss, linked via OCO.

    Args:
        side: the CLOSING side (opposite of entry).
              If you entered long (BUY), closing side is SELL.
        quantity: contracts to close
        target_price: take-profit price (limit order)
        stop_price: stop-loss price (stop order)
        oco_group: shared group ID — when one fills, other cancels
    """
    exit_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY

    target = Order(
        side=exit_side,
        order_type=OrderType.LIMIT,
        quantity=quantity,
        limit_price=target_price,
        tag=f"target_{oco_group}",
        oco_group=oco_group,
    )
    stop = Order(
        side=exit_side,
        order_type=OrderType.STOP,
        quantity=quantity,
        stop_price=stop_price,
        tag=f"stop_{oco_group}",
        oco_group=oco_group,
    )
    return [target, stop]


def validate_order(order: Order) -> tuple[bool, str]:
    """
    Validate an order before queuing. Returns (is_valid, error_message).
    """
    if order.quantity <= 0:
        return False, "quantity must be positive"

    if order.order_type == OrderType.LIMIT and order.limit_price is None:
        return False, "LIMIT order requires limit_price"

    if order.order_type == OrderType.STOP and order.stop_price is None:
        return False, "STOP order requires stop_price"

    if order.order_type == OrderType.STOP_LIMIT:
        if order.stop_price is None:
            return False, "STOP_LIMIT order requires stop_price"
        if order.limit_price is None:
            return False, "STOP_LIMIT order requires limit_price"

    if order.limit_price is not None:
        if order.limit_price <= 0:
            return False, "limit_price must be positive"
        # Check tick alignment
        remainder = round(order.limit_price / MES_TICK_SIZE, 6) % 1
        if remainder > 0.001:
            return False, f"limit_price {order.limit_price} not aligned to tick size {MES_TICK_SIZE}"

    if order.stop_price is not None:
        if order.stop_price <= 0:
            return False, "stop_price must be positive"

    return True, ""
