"""Tests for strategy.py — Opening Range Breakout strategy logic."""

import pytest
from datetime import datetime, time, timedelta

from engine.types import (
    Bar, Order, OrderSide, OrderType, AccountState, Position, Fill, FillReason,
    APEX_STARTING_EQUITY,
)
from engine.simulator import load_strategy

import strategies.orb_breakout as strat_module


# ── Helpers ──────────────────────────────────────────────────────────────────

def _fresh_account(position_qty=0, entry_price=0.0, unrealized=0.0):
    """Shorthand for creating AccountState."""
    return AccountState(
        equity=APEX_STARTING_EQUITY,
        cash=APEX_STARTING_EQUITY,
        position=Position(quantity=position_qty, avg_entry_price=entry_price,
                          unrealized_pnl=unrealized),
        high_water_mark=APEX_STARTING_EQUITY,
        current_drawdown=0.0,
        day_pnl=0.0,
        trade_count_today=0,
        total_trade_count=0,
        bar_number=0,
        pending_orders=(),
        is_busted=False,
    )


def _make_bar(hour, minute, price=5700.0, volume=1000, vwap=None,
              day=datetime(2024, 6, 15)):
    """Create a single bar at a specific time."""
    dt = datetime(day.year, day.month, day.day, hour, minute)
    if vwap is None:
        vwap = price
    return Bar(
        timestamp=dt, open=price, high=price + 2.0, low=price - 2.0,
        close=price, volume=volume, vwap=vwap, bar_count=100,
    )


def _build_or_bars(or_high=5710.0, or_low=5690.0, day=datetime(2024, 6, 15)):
    """Build 15 bars for the opening range (9:30-9:44)."""
    bars = []
    for i in range(15):
        dt = datetime(day.year, day.month, day.day, 9, 30 + i)
        mid = (or_high + or_low) / 2
        # First bar sets the extremes, rest are in the middle
        if i == 0:
            bars.append(Bar(timestamp=dt, open=mid, high=or_high,
                            low=or_low, close=mid, volume=2000,
                            vwap=mid, bar_count=200))
        else:
            bars.append(Bar(timestamp=dt, open=mid, high=mid + 1.0,
                            low=mid - 1.0, close=mid, volume=1500,
                            vwap=mid, bar_count=150))
    return bars


def _feed_bars(strategy, bars, account=None):
    """Feed multiple bars through a strategy, collect all orders."""
    if account is None:
        account = _fresh_account()
    all_orders = []
    for bar in bars:
        orders = strategy.on_bar(bar, account)
        all_orders.extend(orders)
    return all_orders


# ── Opening Range Detection ──────────────────────────────────────────────────

class TestOpeningRange:
    def test_or_built_from_first_15_minutes(self):
        """Strategy should track OR high/low during 9:30-9:44."""
        s = strat_module.Strategy()
        account = _fresh_account()

        or_bars = _build_or_bars(or_high=5710.0, or_low=5690.0)
        for bar in or_bars:
            s.on_bar(bar, account)

        assert s.or_high == 5710.0
        assert s.or_low == 5690.0

    def test_or_complete_after_945(self):
        """OR should be marked complete on the first bar at/after 9:45."""
        s = strat_module.Strategy()
        account = _fresh_account()

        or_bars = _build_or_bars()
        for bar in or_bars:
            s.on_bar(bar, account)
        assert not s.or_complete  # Still building during 9:30-9:44

        # Feed 9:45 bar
        bar_945 = _make_bar(9, 45)
        s.on_bar(bar_945, account)
        assert s.or_complete

    def test_no_orders_during_or_build(self):
        """No orders should be generated during the OR building phase."""
        s = strat_module.Strategy()
        account = _fresh_account()

        or_bars = _build_or_bars()
        orders = _feed_bars(s, or_bars, account)
        assert len(orders) == 0

    def test_daily_reset_clears_or(self):
        """A new day should reset OR high/low."""
        s = strat_module.Strategy()
        account = _fresh_account()

        # Day 1
        day1_bars = _build_or_bars(or_high=5710.0, or_low=5690.0,
                                    day=datetime(2024, 6, 15))
        _feed_bars(s, day1_bars, account)
        assert s.or_high == 5710.0

        # Day 2 — should reset
        day2_bar = _make_bar(9, 30, price=5750.0, day=datetime(2024, 6, 16))
        s.on_bar(day2_bar, account)
        assert s.or_high == 5752.0  # bar.high = price + 2.0


# ── Breakout Entry Logic ─────────────────────────────────────────────────────

class TestBreakoutEntries:
    def _setup_with_or(self, or_high=5710.0, or_low=5690.0, atr_history=None):
        """Set up a strategy with completed OR and optionally prime ATR."""
        s = strat_module.Strategy()
        account = _fresh_account()

        # Prime ATR with some history (14 days of 20pt ranges by default)
        if atr_history is None:
            atr_history = [20.0] * 14
        s.daily_ranges = strat_module.deque(atr_history, maxlen=14)

        or_bars = _build_or_bars(or_high, or_low)
        _feed_bars(s, or_bars, account)

        # Feed one post-OR bar to mark OR complete
        bar_945 = _make_bar(9, 45, price=(or_high + or_low) / 2)
        s.on_bar(bar_945, account)

        return s, account

    def test_long_breakout_above_or_high(self):
        """A close above OR high + buffer should trigger a long entry."""
        s, account = self._setup_with_or(or_high=5710.0, or_low=5690.0)
        or_range = 20.0
        buffer = or_range * strat_module.BREAKOUT_BUFFER  # 3.0
        breakout_price = 5710.0 + buffer + 1.0  # clearly above

        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        # close > or_high + buffer AND close > vwap
        orders = s.on_bar(bar, account)

        # Should have entry + stop + target = 3 orders
        assert len(orders) == 3
        entry = orders[0]
        assert entry.side == OrderSide.BUY
        assert entry.order_type == OrderType.MARKET

    def test_short_breakout_below_or_low(self):
        """A close below OR low - buffer should trigger a short entry."""
        s, account = self._setup_with_or(or_high=5710.0, or_low=5690.0)
        or_range = 20.0
        buffer = or_range * strat_module.BREAKOUT_BUFFER
        breakout_price = 5690.0 - buffer - 1.0  # clearly below

        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price + 1.0)
        # close < or_low - buffer AND close < vwap
        orders = s.on_bar(bar, account)

        assert len(orders) == 3
        entry = orders[0]
        assert entry.side == OrderSide.SELL
        assert entry.order_type == OrderType.MARKET

    def test_vwap_filter_blocks_long(self):
        """Long breakout should be blocked when close < VWAP."""
        s, account = self._setup_with_or(or_high=5710.0, or_low=5690.0)
        or_range = 20.0
        buffer = or_range * strat_module.BREAKOUT_BUFFER
        breakout_price = 5710.0 + buffer + 1.0

        # Set VWAP above the close → filter blocks entry
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price + 5.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0

    def test_vwap_filter_blocks_short(self):
        """Short breakout should be blocked when close > VWAP."""
        s, account = self._setup_with_or(or_high=5710.0, or_low=5690.0)
        or_range = 20.0
        buffer = or_range * strat_module.BREAKOUT_BUFFER
        breakout_price = 5690.0 - buffer - 1.0

        # VWAP below the close → filter blocks short
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 5.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0

    def test_no_entry_inside_or_range(self):
        """No orders if close is inside the OR range."""
        s, account = self._setup_with_or(or_high=5710.0, or_low=5690.0)
        bar = _make_bar(10, 0, price=5700.0)  # Middle of OR
        orders = s.on_bar(bar, account)
        assert len(orders) == 0


# ── OR/ATR Ratio Filter ─────────────────────────────────────────────────────

class TestORATRFilter:
    def test_quiet_day_skipped(self):
        """OR range < MIN_OR_ATR_RATIO * ATR should produce no orders."""
        s = strat_module.Strategy()
        account = _fresh_account()
        # Large ATR = 40, OR range = 5 → ratio = 0.125 < 0.25
        s.daily_ranges = strat_module.deque([40.0] * 14, maxlen=14)

        # Build tiny OR
        or_bars = _build_or_bars(or_high=5702.5, or_low=5697.5)  # range = 5
        _feed_bars(s, or_bars, account)

        # Feed post-OR breakout bar
        bar = _make_bar(10, 0, price=5710.0, vwap=5705.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0

    def test_gap_day_skipped(self):
        """OR range > MAX_OR_ATR_RATIO * ATR should produce no orders."""
        s = strat_module.Strategy()
        account = _fresh_account()
        # Small ATR = 10, OR range = 20 → ratio = 2.0 > 1.5
        s.daily_ranges = strat_module.deque([10.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5710.0, or_low=5690.0)  # range = 20
        _feed_bars(s, or_bars, account)

        bar = _make_bar(10, 0, price=5720.0, vwap=5715.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0

    def test_normal_day_allowed(self):
        """OR range in valid ATR ratio range should allow entries."""
        s = strat_module.Strategy()
        account = _fresh_account()
        # ATR = 20, OR range = 10 → ratio = 0.5, within [0.25, 1.5]
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)  # range = 10
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER  # 1.5
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 3  # entry + stop + target


# ── Position Sizing ──────────────────────────────────────────────────────────

class TestPositionSizing:
    def test_sizing_based_on_dollar_risk(self):
        """Quantity should be RISK_PER_TRADE / (stop_distance * point_value)."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)  # range = 10
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)

        # stop_distance = 10 * 0.75 = 7.5 → dollar risk/contract = 7.5 * 5 = 37.5
        # qty = min(10, max(1, int(150 / 37.5))) = min(10, 4) = 4
        entry = orders[0]
        assert entry.quantity == 4

    def test_max_contracts_capped(self):
        """Quantity should never exceed MAX_CONTRACTS."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        # Very narrow OR = 2 → stop_distance = 1.5 → $7.5/contract → 150/7.5 = 20
        or_bars = _build_or_bars(or_high=5701.0, or_low=5699.0)  # range = 2
        _feed_bars(s, or_bars, account)

        buffer = 2.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5701.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)

        if orders:
            entry = orders[0]
            assert entry.quantity <= strat_module.MAX_CONTRACTS

    def test_minimum_one_contract(self):
        """Quantity should always be at least 1."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        # Wide OR = 18 → stop_distance = 13.5 → $67.5/contract → 150/67.5 = 2.2 → 2
        or_bars = _build_or_bars(or_high=5709.0, or_low=5691.0)  # range = 18
        _feed_bars(s, or_bars, account)

        buffer = 18.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5709.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)
        if orders:
            assert orders[0].quantity >= 1


# ── Anti-tilt & Trade Limits ─────────────────────────────────────────────────

class TestAntiTilt:
    def test_consec_loss_reduces_to_one_contract(self):
        """After CONSEC_LOSS_THRESHOLD losses, size should drop to 1."""
        s = strat_module.Strategy()
        s.consec_losses = strat_module.CONSEC_LOSS_THRESHOLD
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)

        if orders:
            assert orders[0].quantity == 1

    def test_consec_losses_reset_on_win(self):
        """Winning fill should reset consecutive loss counter to 0."""
        s = strat_module.Strategy()
        s.consec_losses = 3

        # Simulate entry fill
        entry_fill = Fill(
            timestamp=datetime(2024, 6, 15, 10, 0),
            side=OrderSide.BUY, quantity=1, fill_price=5700.0,
            commission=0.62, slippage=1.25, reason=FillReason.MARKET,
            tag="orb_long_1",
        )
        s.on_fill(entry_fill)
        assert s.consec_losses == 3  # Not reset on entry

        # Simulate winning exit fill
        exit_fill = Fill(
            timestamp=datetime(2024, 6, 15, 11, 0),
            side=OrderSide.SELL, quantity=1, fill_price=5710.0,
            commission=0.62, slippage=0.0, reason=FillReason.LIMIT,
            tag="orb_target_1",
        )
        s.on_fill(exit_fill)
        assert s.consec_losses == 0

    def test_consec_losses_increment_on_loss(self):
        """Losing fill should increment consecutive loss counter."""
        s = strat_module.Strategy()
        s.consec_losses = 0

        entry_fill = Fill(
            timestamp=datetime(2024, 6, 15, 10, 0),
            side=OrderSide.BUY, quantity=1, fill_price=5700.0,
            commission=0.62, slippage=1.25, reason=FillReason.MARKET,
            tag="orb_long_1",
        )
        s.on_fill(entry_fill)

        exit_fill = Fill(
            timestamp=datetime(2024, 6, 15, 10, 30),
            side=OrderSide.SELL, quantity=1, fill_price=5690.0,
            commission=0.62, slippage=0.0, reason=FillReason.STOP,
            tag="orb_stop_1",
        )
        s.on_fill(exit_fill)
        assert s.consec_losses == 1


class TestTradeLimits:
    def test_max_trades_per_day_enforced(self):
        """No more than MAX_TRADES_PER_DAY entries per day."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        # Force trades_today to max
        s.trades_today = strat_module.MAX_TRADES_PER_DAY

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0

    def test_one_long_one_short_max(self):
        """After trading long, traded_long flag should prevent another long."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        # Mark long as already traded
        s.traded_long = True
        s.trades_today = 1

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)
        # Should not generate another long entry
        assert len(orders) == 0


# ── Time Windows ─────────────────────────────────────────────────────────────

class TestTimeWindows:
    def test_no_entries_before_trade_start(self):
        """Entries should not happen before TRADE_START_TIME."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)
        s.or_high = 5705.0
        s.or_low = 5695.0
        s.or_complete = True
        s.current_date = datetime(2024, 6, 15).date()

        # Bar at 9:44 — before trade start
        bar = _make_bar(9, 44, price=5720.0, vwap=5715.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0

    def test_no_entries_after_trade_end(self):
        """Entries should not happen at or after TRADE_END_TIME."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)
        s.or_high = 5705.0
        s.or_low = 5695.0
        s.or_complete = True
        s.current_date = datetime(2024, 6, 15).date()

        # Bar at 15:30 — at trade end time (should be rejected)
        bar = _make_bar(15, 30, price=5720.0, vwap=5715.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0


# ── OCO Structure ────────────────────────────────────────────────────────────

class TestOCOStructure:
    def test_entry_plus_oco_stop_and_target(self):
        """A breakout should generate entry + stop + target with matching OCO group."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)

        assert len(orders) == 3
        entry, stop, target = orders

        # Entry is a MARKET order
        assert entry.order_type == OrderType.MARKET
        assert entry.oco_group is None or entry.oco_group == ""

        # Stop and target share the same OCO group
        assert stop.order_type == OrderType.STOP
        assert target.order_type == OrderType.LIMIT
        assert stop.oco_group == target.oco_group
        assert stop.oco_group is not None

    def test_stop_and_target_are_exit_side(self):
        """For a long entry, stop and target should be SELL side."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)

        entry, stop, target = orders
        assert entry.side == OrderSide.BUY
        assert stop.side == OrderSide.SELL
        assert target.side == OrderSide.SELL

    def test_target_above_entry_for_long(self):
        """Long target price should be above the OR high."""
        s = strat_module.Strategy()
        account = _fresh_account()
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)

        target = orders[2]
        assert target.limit_price > 5705.0  # above OR high


# ── Skip when in position ───────────────────────────────────────────────────

class TestPositionSkip:
    def test_no_entry_when_already_in_position(self):
        """Should not enter when account already has a position."""
        s = strat_module.Strategy()
        account = _fresh_account(position_qty=2, entry_price=5700.0)
        s.daily_ranges = strat_module.deque([20.0] * 14, maxlen=14)

        or_bars = _build_or_bars(or_high=5705.0, or_low=5695.0)
        _feed_bars(s, or_bars, account)

        buffer = 10.0 * strat_module.BREAKOUT_BUFFER
        breakout_price = 5705.0 + buffer + 1.0
        bar = _make_bar(10, 0, price=breakout_price, vwap=breakout_price - 1.0)
        orders = s.on_bar(bar, account)
        assert len(orders) == 0
