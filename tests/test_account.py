"""Tests for engine/account.py — position tracking, trailing drawdown, bust detection."""

import pytest
from datetime import datetime

from engine.types import (
    Fill, Position, AccountState, OrderSide, FillReason,
    MES_POINT_VALUE, APEX_STARTING_EQUITY, APEX_MAX_TRAILING_DRAWDOWN,
    APEX_MAX_MES_CONTRACTS,
)
from engine.account import (
    create_initial_account, apply_fill, update_unrealized,
    reset_daily, validate_order_size, _compute_unrealized,
)


def _make_fill(side=OrderSide.BUY, quantity=1, price=5700.0,
               commission=0.62, tag="test", reason=FillReason.MARKET):
    return Fill(
        timestamp=datetime(2024, 6, 15, 10, 30),
        side=side, quantity=quantity, fill_price=price,
        commission=commission, slippage=0.0, reason=reason, tag=tag,
    )


class TestCreateInitialAccount:
    def test_starting_equity(self):
        acc = create_initial_account()
        assert acc.equity == APEX_STARTING_EQUITY

    def test_flat_position(self):
        acc = create_initial_account()
        assert acc.position.quantity == 0
        assert acc.position.avg_entry_price == 0.0

    def test_no_drawdown(self):
        acc = create_initial_account()
        assert acc.current_drawdown == 0.0
        assert acc.high_water_mark == APEX_STARTING_EQUITY

    def test_not_busted(self):
        acc = create_initial_account()
        assert acc.is_busted is False

    def test_zero_trades(self):
        acc = create_initial_account()
        assert acc.total_trade_count == 0
        assert acc.trade_count_today == 0


class TestApplyFillOpenPosition:
    def test_open_long(self, fresh_account):
        fill = _make_fill(side=OrderSide.BUY, quantity=2, price=5700.0)
        acc = apply_fill(fresh_account, fill)
        assert acc.position.quantity == 2
        assert acc.position.avg_entry_price == 5700.0

    def test_open_short(self, fresh_account):
        fill = _make_fill(side=OrderSide.SELL, quantity=3, price=5700.0)
        acc = apply_fill(fresh_account, fill)
        assert acc.position.quantity == -3
        assert acc.position.avg_entry_price == 5700.0

    def test_commission_deducted(self, fresh_account):
        fill = _make_fill(commission=1.24)
        acc = apply_fill(fresh_account, fill)
        assert acc.cash < fresh_account.cash


class TestApplyFillClosePosition:
    def test_close_long_profit(self, account_with_long_position):
        """Close long at higher price = profit."""
        fill = _make_fill(side=OrderSide.SELL, quantity=2, price=5710.0)
        acc = apply_fill(account_with_long_position, fill)
        assert acc.position.quantity == 0
        # PnL: (5710 - 5700) * 5 * 2 = $100
        expected_cash = account_with_long_position.cash + 100.0 - fill.commission
        assert acc.cash == pytest.approx(expected_cash)

    def test_close_long_loss(self, account_with_long_position):
        """Close long at lower price = loss."""
        fill = _make_fill(side=OrderSide.SELL, quantity=2, price=5695.0)
        acc = apply_fill(account_with_long_position, fill)
        assert acc.position.quantity == 0
        # PnL: (5695 - 5700) * 5 * 2 = -$50
        expected_cash = account_with_long_position.cash - 50.0 - fill.commission
        assert acc.cash == pytest.approx(expected_cash)

    def test_avg_entry_reset_on_flat(self, account_with_long_position):
        fill = _make_fill(side=OrderSide.SELL, quantity=2, price=5700.0)
        acc = apply_fill(account_with_long_position, fill)
        assert acc.position.avg_entry_price == 0.0


class TestApplyFillPartialClose:
    def test_partial_close_reduces_quantity(self, account_with_long_position):
        """Sell 1 of 2 long contracts."""
        fill = _make_fill(side=OrderSide.SELL, quantity=1, price=5705.0)
        acc = apply_fill(account_with_long_position, fill)
        assert acc.position.quantity == 1

    def test_partial_close_preserves_avg_entry(self, account_with_long_position):
        fill = _make_fill(side=OrderSide.SELL, quantity=1, price=5705.0)
        acc = apply_fill(account_with_long_position, fill)
        assert acc.position.avg_entry_price == 5700.0  # unchanged

    def test_partial_close_realizes_pnl(self, account_with_long_position):
        fill = _make_fill(side=OrderSide.SELL, quantity=1, price=5705.0)
        acc = apply_fill(account_with_long_position, fill)
        # Realized PnL on 1 contract: (5705-5700)*5 = $25
        expected_cash = account_with_long_position.cash + 25.0 - fill.commission
        assert acc.cash == pytest.approx(expected_cash)


class TestApplyFillReversal:
    def test_long_to_short_reversal(self, account_with_long_position):
        """Sell 4 when long 2 → net short 2."""
        fill = _make_fill(side=OrderSide.SELL, quantity=4, price=5705.0)
        acc = apply_fill(account_with_long_position, fill)
        assert acc.position.quantity == -2
        assert acc.position.avg_entry_price == 5705.0  # new entry at fill price


class TestTrailingDrawdown:
    def test_hwm_increases_with_profit(self, fresh_account):
        fill = _make_fill(side=OrderSide.BUY, quantity=1, price=5700.0)
        acc = apply_fill(fresh_account, fill)
        # Simulate price increase
        acc = update_unrealized(acc, 5710.0)
        # Unrealized PnL: (5710-5700)*5 = $50
        assert acc.high_water_mark >= APEX_STARTING_EQUITY

    def test_drawdown_from_hwm(self, fresh_account):
        # Open long, price goes up then down
        fill = _make_fill(side=OrderSide.BUY, quantity=1, price=5700.0)
        acc = apply_fill(fresh_account, fill)
        acc = update_unrealized(acc, 5720.0)  # equity goes up by $100
        new_hwm = acc.high_water_mark
        acc = update_unrealized(acc, 5710.0)  # equity drops back
        assert acc.current_drawdown > 0
        assert acc.high_water_mark == new_hwm  # HWM doesn't decrease

    def test_bust_at_3k_drawdown(self, account_near_bust):
        """Account near $3K DD should bust with one more loss."""
        fill = _make_fill(side=OrderSide.BUY, quantity=1, price=5700.0)
        acc = apply_fill(account_near_bust, fill)
        acc = update_unrealized(acc, 5680.0)  # -$100 unrealized
        assert acc.is_busted is True

    def test_no_bust_just_under(self):
        """Drawdown just under $3K should NOT bust."""
        acc = create_initial_account()
        fill = _make_fill(side=OrderSide.BUY, quantity=1, price=5700.0)
        acc = apply_fill(acc, fill)
        # Price drop that gives drawdown just under $3000
        # Need equity to drop by just under 3K
        # $2999 drop = 2999/5 = 599.8 points
        acc = update_unrealized(acc, 5700.0 - 599.0)
        assert acc.is_busted is False


class TestUpdateUnrealized:
    def test_long_mtm_up(self, account_with_long_position):
        acc = update_unrealized(account_with_long_position, 5710.0)
        # 2 contracts * (5710-5700) * 5 = $100
        assert acc.position.unrealized_pnl == pytest.approx(100.0)

    def test_long_mtm_down(self, account_with_long_position):
        acc = update_unrealized(account_with_long_position, 5695.0)
        # 2 contracts * (5695-5700) * 5 = -$50
        assert acc.position.unrealized_pnl == pytest.approx(-50.0)

    def test_flat_position_mtm(self, fresh_account):
        acc = update_unrealized(fresh_account, 5700.0)
        assert acc.position.unrealized_pnl == 0.0
        assert acc.equity == acc.cash


class TestResetDaily:
    def test_resets_day_pnl(self, account_with_long_position):
        acc = account_with_long_position._replace(day_pnl=500.0)
        acc = reset_daily(acc)
        assert acc.day_pnl == 0.0

    def test_resets_trade_count_today(self, account_with_long_position):
        acc = reset_daily(account_with_long_position)
        assert acc.trade_count_today == 0

    def test_preserves_total_trade_count(self, account_with_long_position):
        acc = reset_daily(account_with_long_position)
        assert acc.total_trade_count == account_with_long_position.total_trade_count


class TestValidateOrderSize:
    def test_within_limit(self, fresh_account):
        assert validate_order_size(fresh_account, 5, OrderSide.BUY) is True

    def test_at_limit(self, fresh_account):
        assert validate_order_size(fresh_account, APEX_MAX_MES_CONTRACTS, OrderSide.BUY) is True

    def test_over_limit(self, fresh_account):
        assert validate_order_size(fresh_account, APEX_MAX_MES_CONTRACTS + 1, OrderSide.BUY) is False

    def test_closing_always_ok(self, account_with_long_position):
        """Selling to close should always be allowed."""
        assert validate_order_size(account_with_long_position, 2, OrderSide.SELL) is True


class TestComputeUnrealized:
    def test_long_profit(self):
        assert _compute_unrealized(5700.0, 5710.0, 2) == pytest.approx(100.0)

    def test_short_profit(self):
        assert _compute_unrealized(5710.0, 5700.0, -2) == pytest.approx(100.0)

    def test_flat(self):
        assert _compute_unrealized(5700.0, 5710.0, 0) == 0.0
