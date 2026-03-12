"""Shared test fixtures for autoresearch-mes test suite.

Provides realistic Bar, Fill, Trade, and AccountState objects for use
across all test files. Bars are modeled after real MES 1-minute data
with ES-equivalent price levels (~5700).
"""

import pytest
from datetime import datetime, date, time, timedelta

from engine.types import (
    Bar, Order, Fill, Trade, DailyPnL, Position, AccountState, BacktestResult,
    OrderSide, OrderType, FillReason,
    MES_TICK_SIZE, MES_POINT_VALUE, MES_COMMISSION_PER_SIDE,
    APEX_STARTING_EQUITY, APEX_MAX_TRAILING_DRAWDOWN, APEX_PROFIT_TARGET,
)


# ── Bar fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_bar():
    """A typical mid-day 1-minute MES bar."""
    return Bar(
        timestamp=datetime(2024, 6, 15, 10, 30),
        open=5700.00,
        high=5701.50,
        low=5699.25,
        close=5700.75,
        volume=1500,
        vwap=5700.50,
        bar_count=200,
    )


@pytest.fixture
def opening_bar():
    """A bar at 9:30 ET (market open, wider spreads)."""
    return Bar(
        timestamp=datetime(2024, 6, 15, 9, 30),
        open=5698.00,
        high=5703.00,
        low=5696.00,
        close=5701.00,
        volume=3000,
        vwap=5699.50,
        bar_count=500,
    )


@pytest.fixture
def closing_bar():
    """A bar near 15:55 ET (force close time)."""
    return Bar(
        timestamp=datetime(2024, 6, 15, 15, 55),
        open=5710.00,
        high=5711.00,
        low=5709.00,
        close=5710.50,
        volume=2000,
        vwap=5710.25,
        bar_count=300,
    )


@pytest.fixture
def low_volume_bar():
    """A low-volume bar (bar_count < 50 threshold)."""
    return Bar(
        timestamp=datetime(2024, 6, 15, 12, 30),
        open=5700.00,
        high=5700.50,
        low=5699.75,
        close=5700.25,
        volume=100,
        vwap=5700.00,
        bar_count=20,
    )


@pytest.fixture
def zero_volume_bar():
    """A bar with zero volume (extreme illiquidity)."""
    return Bar(
        timestamp=datetime(2024, 6, 15, 12, 45),
        open=5700.00,
        high=5700.25,
        low=5699.75,
        close=5700.00,
        volume=0,
        vwap=5700.00,
        bar_count=0,
    )


# ── Account fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def fresh_account():
    """A fresh Apex 100K account with no trades."""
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


@pytest.fixture
def account_with_long_position():
    """Account with an existing long position of 2 contracts at 5700."""
    return AccountState(
        equity=APEX_STARTING_EQUITY,
        cash=APEX_STARTING_EQUITY,
        position=Position(quantity=2, avg_entry_price=5700.00, unrealized_pnl=0.0),
        high_water_mark=APEX_STARTING_EQUITY,
        current_drawdown=0.0,
        day_pnl=0.0,
        trade_count_today=1,
        total_trade_count=1,
        bar_number=10,
        pending_orders=(),
        is_busted=False,
    )


@pytest.fixture
def account_near_bust():
    """Account very close to the $3K trailing drawdown bust threshold."""
    return AccountState(
        equity=APEX_STARTING_EQUITY - 2900.0,
        cash=APEX_STARTING_EQUITY - 2900.0,
        position=Position(),
        high_water_mark=APEX_STARTING_EQUITY,
        current_drawdown=2900.0,
        day_pnl=-2900.0,
        trade_count_today=5,
        total_trade_count=10,
        bar_number=100,
        pending_orders=(),
        is_busted=False,
    )


# ── Fill fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def long_entry_fill():
    """A market buy fill for 1 contract."""
    return Fill(
        timestamp=datetime(2024, 6, 15, 10, 31),
        side=OrderSide.BUY,
        quantity=1,
        fill_price=5700.25,
        commission=0.62,
        slippage=1.25,
        reason=FillReason.MARKET,
        tag="orb_long_1",
    )


@pytest.fixture
def long_exit_fill():
    """A limit sell fill closing the long."""
    return Fill(
        timestamp=datetime(2024, 6, 15, 11, 15),
        side=OrderSide.SELL,
        quantity=1,
        fill_price=5705.00,
        commission=0.62,
        slippage=0.0,
        reason=FillReason.LIMIT,
        tag="orb_target_1",
    )


# ── Trade fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def winning_trade():
    """A winning long trade with realistic PnL."""
    return Trade(
        entry_time=datetime(2024, 6, 15, 10, 31),
        exit_time=datetime(2024, 6, 15, 11, 15),
        side=OrderSide.BUY,
        quantity=1,
        entry_price=5700.25,
        exit_price=5705.00,
        gross_pnl=23.75,  # (5705-5700.25) * 5.0 * 1
        commission=1.24,
        net_pnl=22.51,
        entry_tag="orb_long_1",
        exit_tag="orb_target_1",
        bars_held=44,
    )


@pytest.fixture
def losing_trade():
    """A losing long trade stopped out."""
    return Trade(
        entry_time=datetime(2024, 6, 15, 10, 31),
        exit_time=datetime(2024, 6, 15, 10, 45),
        side=OrderSide.BUY,
        quantity=1,
        entry_price=5700.25,
        exit_price=5696.50,
        gross_pnl=-18.75,  # (5696.50-5700.25) * 5.0 * 1
        commission=1.24,
        net_pnl=-19.99,
        entry_tag="orb_long_2",
        exit_tag="orb_stop_2",
        bars_held=14,
    )


# ── Multi-bar synthetic data ─────────────────────────────────────────────────

@pytest.fixture
def synthetic_day_bars():
    """Generate a full synthetic trading day (390 bars, 9:30-16:00)."""
    bars = []
    base_price = 5700.0
    dt = datetime(2024, 6, 15, 9, 30)
    for i in range(390):
        # Simple random walk with drift
        offset = (i % 20 - 10) * 0.25  # oscillate ±2.5 points
        price = base_price + offset
        bars.append(Bar(
            timestamp=dt + timedelta(minutes=i),
            open=price,
            high=price + 1.0,
            low=price - 1.0,
            close=price + 0.25,
            volume=1000 + i * 5,
            vwap=price,
            bar_count=100 + i,
        ))
    return bars


@pytest.fixture
def multi_day_bars():
    """Generate 3 days of synthetic bars (useful for splits/walk-forward tests)."""
    bars = []
    base_dates = [
        datetime(2024, 6, 13, 9, 30),  # Thursday
        datetime(2024, 6, 14, 9, 30),  # Friday
        datetime(2024, 6, 17, 9, 30),  # Monday (skip weekend)
    ]
    base_price = 5700.0
    for day_idx, day_start in enumerate(base_dates):
        day_drift = day_idx * 5.0  # each day drifts up 5 pts
        for i in range(390):
            price = base_price + day_drift + (i % 10 - 5) * 0.25
            bars.append(Bar(
                timestamp=day_start + timedelta(minutes=i),
                open=price,
                high=price + 0.75,
                low=price - 0.75,
                close=price + 0.25,
                volume=1000,
                vwap=price,
                bar_count=100,
            ))
    return bars


@pytest.fixture
def sample_trades():
    """A list of 10 mixed-result trades for metric testing."""
    trades = []
    base_time = datetime(2024, 6, 15, 10, 0)
    # 6 winners, 4 losers for 60% win rate
    pnls = [25.0, -15.0, 30.0, -20.0, 18.0, 22.0, -12.0, 35.0, -25.0, 28.0]
    for i, pnl in enumerate(pnls):
        entry_price = 5700.0
        exit_price = entry_price + pnl / MES_POINT_VALUE
        comm = MES_COMMISSION_PER_SIDE * 2
        trades.append(Trade(
            entry_time=base_time + timedelta(minutes=i * 30),
            exit_time=base_time + timedelta(minutes=i * 30 + 15),
            side=OrderSide.BUY,
            quantity=1,
            entry_price=entry_price,
            exit_price=exit_price,
            gross_pnl=pnl + comm,  # gross before commission
            commission=comm,
            net_pnl=pnl,  # net after commission
            entry_tag=f"trade_{i}",
            exit_tag=f"exit_{i}",
            bars_held=15,
        ))
    return trades


@pytest.fixture
def sample_daily_pnls():
    """10 days of PnL data with realistic variation."""
    base_date = date(2024, 6, 10)  # Monday
    pnls_data = [
        (50.0, 3), (-30.0, 2), (80.0, 4), (-20.0, 1), (40.0, 2),
        (0.0, 0), (0.0, 0),  # weekend (won't appear in real data)
        (60.0, 3), (-45.0, 2), (35.0, 2),
    ]
    result = []
    day = 0
    for pnl, tc in pnls_data:
        d = base_date + timedelta(days=day)
        # Skip weekends
        while d.weekday() >= 5:
            day += 1
            d = base_date + timedelta(days=day)
        result.append(DailyPnL(date=d, pnl=pnl, trade_count=tc))
        day += 1
    return result
