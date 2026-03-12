"""Tests for engine/orders.py — order matching, OCO, gap fills, validation."""

import pytest
from datetime import datetime

from engine.types import (
    Bar, Order, Fill, OrderSide, OrderType, FillReason,
    MES_TICK_SIZE, MES_POINT_VALUE,
)
from engine.orders import match_orders, validate_order, create_bracket_order


def _make_bar(open=5700.0, high=5705.0, low=5695.0, close=5702.0,
              volume=1000, vwap=5700.0, bar_count=100,
              ts=None):
    """Helper to create a Bar with sensible defaults."""
    if ts is None:
        ts = datetime(2024, 6, 15, 10, 30)
    return Bar(timestamp=ts, open=open, high=high, low=low, close=close,
               volume=volume, vwap=vwap, bar_count=bar_count)


# ── Market Orders ─────────────────────────────────────────────────────────────

class TestMarketOrders:
    def test_market_buy_fills_at_open_plus_slippage(self):
        bar = _make_bar(open=5700.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 1
        assert len(remaining) == 0
        assert fills[0].fill_price >= bar.open  # slips up for buy
        assert fills[0].reason == FillReason.MARKET

    def test_market_sell_fills_at_open_minus_slippage(self):
        bar = _make_bar(open=5700.0)
        order = Order(side=OrderSide.SELL, order_type=OrderType.MARKET, quantity=1)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price <= bar.open  # slips down for sell

    def test_market_always_fills(self):
        """Market orders are guaranteed to fill."""
        bar = _make_bar(volume=1)  # even with very low volume
        order = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 1

    def test_market_commission_applied(self):
        bar = _make_bar()
        order = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=2)
        fills, _ = match_orders([order], bar)
        assert fills[0].commission > 0


# ── Limit Orders ──────────────────────────────────────────────────────────────

class TestLimitOrders:
    def test_buy_limit_fills_when_low_below(self):
        """BUY LIMIT fills if bar.low < limit_price."""
        bar = _make_bar(low=5695.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT,
                      quantity=1, limit_price=5698.0)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price == 5698.0  # limit orders fill at limit
        assert fills[0].slippage == 0.0  # no slippage on limits

    def test_buy_limit_no_fill_when_above(self):
        """BUY LIMIT does NOT fill if bar never goes below limit."""
        bar = _make_bar(low=5699.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT,
                      quantity=1, limit_price=5698.0)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 0
        assert len(remaining) == 1

    def test_sell_limit_fills_when_high_above(self):
        """SELL LIMIT fills if bar.high > limit_price."""
        bar = _make_bar(high=5710.0)
        order = Order(side=OrderSide.SELL, order_type=OrderType.LIMIT,
                      quantity=1, limit_price=5708.0)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price == 5708.0

    def test_sell_limit_no_fill_when_below(self):
        bar = _make_bar(high=5706.0)
        order = Order(side=OrderSide.SELL, order_type=OrderType.LIMIT,
                      quantity=1, limit_price=5708.0)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 0

    def test_limit_touching_exact_price_no_fill(self):
        """Strict inequality — touching is NOT enough for fill."""
        bar = _make_bar(low=5698.0)  # low == limit, not below
        order = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT,
                      quantity=1, limit_price=5698.0)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 0

    def test_limit_no_limit_price_returns_none(self):
        """LIMIT order without limit_price should not fill."""
        bar = _make_bar()
        order = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=1)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 0


# ── Stop Orders ───────────────────────────────────────────────────────────────

class TestStopOrders:
    def test_buy_stop_triggers_above(self):
        """BUY STOP triggers when bar.high > stop_price."""
        bar = _make_bar(high=5710.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.STOP,
                      quantity=1, stop_price=5708.0)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price >= 5708.0  # stop + slippage

    def test_sell_stop_triggers_below(self):
        """SELL STOP triggers when bar.low < stop_price."""
        bar = _make_bar(low=5690.0)
        order = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                      quantity=1, stop_price=5695.0)
        fills, remaining = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price <= 5695.0  # stop + adverse slippage

    def test_stop_no_trigger(self):
        """Stop should not trigger if bar doesn't cross stop level."""
        bar = _make_bar(high=5703.0, low=5697.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.STOP,
                      quantity=1, stop_price=5708.0)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 0

    def test_gap_fill_buy_stop(self):
        """If bar opens above stop, fill at open (gap fill) + slippage."""
        bar = _make_bar(open=5712.0, high=5715.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.STOP,
                      quantity=1, stop_price=5708.0)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 1
        # Gap fill: fills at open + slippage, not at stop price
        assert fills[0].fill_price >= bar.open

    def test_gap_fill_sell_stop(self):
        """If bar opens below stop, fill at open (gap fill) + slippage."""
        bar = _make_bar(open=5690.0, low=5688.0)
        order = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                      quantity=1, stop_price=5695.0)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price <= bar.open


# ── Stop-Limit Orders ────────────────────────────────────────────────────────

class TestStopLimitOrders:
    def test_stop_limit_fills_both_conditions(self):
        """Stop triggers AND limit reachable = fill at limit price."""
        bar = _make_bar(open=5700.0, high=5712.0, low=5698.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.STOP_LIMIT,
                      quantity=1, stop_price=5708.0, limit_price=5710.0)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 1
        assert fills[0].fill_price == 5710.0

    def test_stop_limit_stop_triggers_limit_unreachable(self):
        """Stop triggers but limit NOT reachable = no fill."""
        bar = _make_bar(open=5700.0, high=5712.0, low=5708.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.STOP_LIMIT,
                      quantity=1, stop_price=5708.0, limit_price=5705.0)
        # Stop triggers (high > 5708), but limit=5705 not reachable (low=5708 > 5705? no, 5708 > 5705)
        # Actually low=5708 > limit=5705, so bar.low <= 5705 is false
        fills, _ = match_orders([order], bar)
        assert len(fills) == 0

    def test_stop_limit_no_trigger(self):
        """Stop doesn't trigger = no fill."""
        bar = _make_bar(high=5706.0)
        order = Order(side=OrderSide.BUY, order_type=OrderType.STOP_LIMIT,
                      quantity=1, stop_price=5708.0, limit_price=5710.0)
        fills, _ = match_orders([order], bar)
        assert len(fills) == 0


# ── OCO (One-Cancels-Other) ──────────────────────────────────────────────────

class TestOCOOrders:
    def test_oco_cancel_on_fill(self):
        """When one OCO order fills, others in the group are cancelled."""
        bar = _make_bar(high=5710.0, low=5690.0)
        stop = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                     quantity=1, stop_price=5692.0, oco_group="bracket_1")
        target = Order(side=OrderSide.SELL, order_type=OrderType.LIMIT,
                       quantity=1, limit_price=5708.0, oco_group="bracket_1")
        fills, remaining = match_orders([stop, target], bar)
        # Stop should process first (priority), then target gets cancelled
        assert len(fills) == 1
        assert len(remaining) == 0  # target cancelled, not remaining

    def test_oco_independent_groups(self):
        """Orders in different OCO groups don't cancel each other."""
        bar = _make_bar(high=5710.0, low=5690.0)
        stop1 = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                      quantity=1, stop_price=5692.0, oco_group="bracket_1")
        stop2 = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                      quantity=1, stop_price=5692.0, oco_group="bracket_2")
        fills, _ = match_orders([stop1, stop2], bar)
        assert len(fills) == 2

    def test_oco_no_group_unaffected(self):
        """Orders without OCO group are not affected by OCO logic."""
        bar = _make_bar(high=5710.0, low=5690.0)
        order1 = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                       quantity=1, stop_price=5692.0)
        order2 = Order(side=OrderSide.SELL, order_type=OrderType.LIMIT,
                       quantity=1, limit_price=5708.0)
        fills, _ = match_orders([order1, order2], bar)
        assert len(fills) == 2


# ── Order Priority ────────────────────────────────────────────────────────────

class TestOrderPriority:
    def test_stops_process_before_limits(self):
        """Stops should process before limits (worst-case first)."""
        bar = _make_bar(high=5710.0, low=5690.0)
        # Both should fill, but stop should process first
        stop = Order(side=OrderSide.SELL, order_type=OrderType.STOP,
                     quantity=1, stop_price=5692.0, tag="stop",
                     oco_group="test")
        limit = Order(side=OrderSide.SELL, order_type=OrderType.LIMIT,
                      quantity=1, limit_price=5708.0, tag="limit",
                      oco_group="test")
        fills, _ = match_orders([limit, stop], bar)
        # Only one fills due to OCO, and it should be the stop
        assert len(fills) == 1
        assert fills[0].tag == "stop"


# ── Bracket Orders ────────────────────────────────────────────────────────────

class TestBracketOrders:
    def test_bracket_creates_two_orders(self):
        orders = create_bracket_order(
            side=OrderSide.BUY, quantity=1,
            target_price=5710.0, stop_price=5695.0,
            oco_group="bracket_1"
        )
        assert len(orders) == 2

    def test_bracket_orders_share_oco(self):
        orders = create_bracket_order(
            side=OrderSide.BUY, quantity=1,
            target_price=5710.0, stop_price=5695.0,
            oco_group="bracket_1"
        )
        assert all(o.oco_group == "bracket_1" for o in orders)

    def test_bracket_exit_side_is_opposite(self):
        """Bracket exit side should be opposite of entry side."""
        orders = create_bracket_order(
            side=OrderSide.BUY, quantity=1,
            target_price=5710.0, stop_price=5695.0,
            oco_group="b1"
        )
        assert all(o.side == OrderSide.SELL for o in orders)

    def test_bracket_for_short_entry(self):
        orders = create_bracket_order(
            side=OrderSide.SELL, quantity=2,
            target_price=5690.0, stop_price=5710.0,
            oco_group="b2"
        )
        assert all(o.side == OrderSide.BUY for o in orders)
        assert all(o.quantity == 2 for o in orders)


# ── Order Validation ──────────────────────────────────────────────────────────

class TestValidateOrder:
    def test_valid_market_order(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
        valid, msg = validate_order(o)
        assert valid is True

    def test_zero_quantity_rejected(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=0)
        valid, msg = validate_order(o)
        assert valid is False
        assert "quantity" in msg

    def test_negative_quantity_rejected(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=-1)
        valid, msg = validate_order(o)
        assert valid is False

    def test_limit_without_price_rejected(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT, quantity=1)
        valid, msg = validate_order(o)
        assert valid is False
        assert "limit_price" in msg

    def test_stop_without_price_rejected(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.STOP, quantity=1)
        valid, msg = validate_order(o)
        assert valid is False
        assert "stop_price" in msg

    def test_stop_limit_needs_both_prices(self):
        o1 = Order(side=OrderSide.BUY, order_type=OrderType.STOP_LIMIT,
                   quantity=1, stop_price=5700.0)
        valid1, _ = validate_order(o1)
        assert valid1 is False

        o2 = Order(side=OrderSide.BUY, order_type=OrderType.STOP_LIMIT,
                   quantity=1, limit_price=5700.0)
        valid2, _ = validate_order(o2)
        assert valid2 is False

    def test_negative_limit_price_rejected(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=1, limit_price=-100.0)
        valid, _ = validate_order(o)
        assert valid is False

    def test_tick_misaligned_limit_rejected(self):
        """Limit price must be on tick boundary (multiples of 0.25)."""
        o = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=1, limit_price=5700.10)
        valid, msg = validate_order(o)
        assert valid is False
        assert "tick" in msg.lower()

    def test_tick_aligned_limit_accepted(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=1, limit_price=5700.25)
        valid, _ = validate_order(o)
        assert valid is True
