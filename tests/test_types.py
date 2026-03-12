"""Tests for engine/types.py — NamedTuple immutability, field counts, constants."""

import pytest
from datetime import datetime

from engine.types import (
    Bar, Order, Fill, Trade, DailyPnL, Position, AccountState, BacktestResult,
    OrderSide, OrderType, FillReason,
    MES_TICK_SIZE, MES_TICK_VALUE, MES_POINT_VALUE, MES_COMMISSION_PER_SIDE,
    ES_TICK_SIZE, ES_POINT_VALUE,
    APEX_STARTING_EQUITY, APEX_PROFIT_TARGET, APEX_MAX_TRAILING_DRAWDOWN,
    APEX_MAX_MES_CONTRACTS, APEX_MAX_ES_CONTRACTS, APEX_FORCE_CLOSE_TIME_ET,
)


class TestBar:
    def test_bar_field_count(self):
        assert len(Bar._fields) == 8

    def test_bar_immutable(self, sample_bar):
        with pytest.raises(AttributeError):
            sample_bar.close = 9999.0

    def test_bar_namedtuple_access(self, sample_bar):
        assert sample_bar.open == 5700.00
        assert sample_bar.high == 5701.50
        assert sample_bar.low == 5699.25
        assert sample_bar.close == 5700.75
        assert sample_bar.volume == 1500

    def test_bar_index_access(self, sample_bar):
        assert sample_bar[0] == sample_bar.timestamp
        assert sample_bar[4] == sample_bar.close


class TestOrder:
    def test_order_field_count(self):
        assert len(Order._fields) == 7

    def test_order_defaults(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
        assert o.limit_price is None
        assert o.stop_price is None
        assert o.tag == ""
        assert o.oco_group is None

    def test_order_immutable(self):
        o = Order(side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
        with pytest.raises(AttributeError):
            o.quantity = 5


class TestFill:
    def test_fill_field_count(self):
        assert len(Fill._fields) == 8


class TestTrade:
    def test_trade_field_count(self):
        assert len(Trade._fields) == 12

    def test_winning_trade_pnl(self, winning_trade):
        assert winning_trade.net_pnl > 0
        assert winning_trade.gross_pnl > winning_trade.net_pnl

    def test_losing_trade_pnl(self, losing_trade):
        assert losing_trade.net_pnl < 0


class TestPosition:
    def test_flat_position_defaults(self):
        p = Position()
        assert p.quantity == 0
        assert p.avg_entry_price == 0.0
        assert p.unrealized_pnl == 0.0

    def test_position_field_count(self):
        assert len(Position._fields) == 3


class TestAccountState:
    def test_account_field_count(self):
        assert len(AccountState._fields) == 11

    def test_account_immutable(self, fresh_account):
        with pytest.raises(AttributeError):
            fresh_account.equity = 999999.0


class TestEnums:
    def test_order_side_values(self):
        assert OrderSide.BUY.value == "BUY"
        assert OrderSide.SELL.value == "SELL"

    def test_order_type_values(self):
        assert OrderType.MARKET.value == "MARKET"
        assert OrderType.LIMIT.value == "LIMIT"
        assert OrderType.STOP.value == "STOP"
        assert OrderType.STOP_LIMIT.value == "STOP_LIMIT"

    def test_fill_reason_values(self):
        assert FillReason.FORCE_CLOSE.value == "FORCE_CLOSE"


class TestConstants:
    """Verify MES/ES/Apex constants match real-world contract specs."""

    def test_mes_tick_size(self):
        assert MES_TICK_SIZE == 0.25

    def test_mes_tick_value(self):
        assert MES_TICK_VALUE == 1.25

    def test_mes_point_value(self):
        assert MES_POINT_VALUE == 5.00

    def test_tick_value_equals_point_over_four(self):
        """1 point = 4 ticks, so tick_value = point_value / 4."""
        assert MES_TICK_VALUE == MES_POINT_VALUE / 4

    def test_mes_commission(self):
        assert MES_COMMISSION_PER_SIDE == 0.62

    def test_es_is_10x_mes(self):
        """ES point value should be 10x MES."""
        assert ES_POINT_VALUE == MES_POINT_VALUE * 10

    def test_apex_starting_equity(self):
        assert APEX_STARTING_EQUITY == 100_000.0

    def test_apex_profit_target(self):
        assert APEX_PROFIT_TARGET == 6_000.0

    def test_apex_max_trailing_drawdown(self):
        assert APEX_MAX_TRAILING_DRAWDOWN == 3_000.0

    def test_apex_max_mes_contracts(self):
        assert APEX_MAX_MES_CONTRACTS == 10

    def test_apex_force_close_time(self):
        assert APEX_FORCE_CLOSE_TIME_ET == (15, 55)
