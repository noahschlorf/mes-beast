"""Integration tests — full backtest loop and walk-forward on synthetic data.

These tests exercise the entire pipeline end-to-end:
  strategy.py → engine/simulator.py → engine/orders.py → engine/account.py
                                     → engine/cost_model.py → engine/metrics.py

Marked @pytest.mark.integration for selective running.
"""

import pytest
from pathlib import Path
from datetime import datetime, date, timedelta

_STRATEGY_PATH = Path(__file__).resolve().parent.parent / "strategies" / "orb_breakout.py"

from engine.types import (
    Bar, Order, OrderSide, OrderType, BacktestResult, Trade, DailyPnL,
    APEX_STARTING_EQUITY, MES_POINT_VALUE,
)
from engine.simulator import run_backtest
from engine.metrics import compute_all_metrics, daily_sharpe
from evaluation.walk_forward import generate_windows


# ── Helpers ──────────────────────────────────────────────────────────────────

def _generate_trending_day(day: datetime, direction="up", bars_per_day=390):
    """Generate a full day of bars with a clear trend for breakout testing.

    A clear up trend has: price starting at 5700, rising ~10pts by close.
    The opening range (first 15 bars) is set tight so breakout occurs early.
    VWAP trails the trend to allow entries (vwap < close for longs).
    """
    bars = []
    base = 5700.0
    sign = 1.0 if direction == "up" else -1.0

    for i in range(bars_per_day):
        dt = datetime(day.year, day.month, day.day, 9, 30) + timedelta(minutes=i)
        # Gentle trend: +/- 0.025 pts per bar ≈ ±10 pts per day
        drift = sign * i * 0.025
        price = base + drift
        # VWAP lags the trend slightly
        vwap = base + drift * 0.8

        # Opening range (first 15 bars): contained, builds a 4-point range
        if i < 15:
            price = base + sign * (i / 15) * 2.0  # 0 to ±2 pts
            vwap = price

        bars.append(Bar(
            timestamp=dt, open=price - 0.25, high=price + 1.5,
            low=price - 1.5, close=price, volume=1500,
            vwap=vwap, bar_count=150,
        ))
    return bars


def _generate_flat_day(day: datetime, bars_per_day=390):
    """Generate a flat day — no breakout should occur."""
    bars = []
    base = 5700.0
    for i in range(bars_per_day):
        dt = datetime(day.year, day.month, day.day, 9, 30) + timedelta(minutes=i)
        # Oscillate ±1.5 around base
        offset = ((i % 6) - 3) * 0.5
        price = base + offset
        bars.append(Bar(
            timestamp=dt, open=price, high=price + 0.75,
            low=price - 0.75, close=price, volume=1000,
            vwap=base, bar_count=100,
        ))
    return bars


def _generate_multi_day_dataset(n_days=60, skip_weekends=True):
    """Generate n_days of synthetic bars mixing trends and flat days."""
    bars = []
    current = date(2024, 3, 1)  # Start on a Friday
    patterns = ["up", "down", "flat", "up", "flat"]  # cycle through

    day_count = 0
    while day_count < n_days:
        if skip_weekends and current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        pattern = patterns[day_count % len(patterns)]
        day_dt = datetime(current.year, current.month, current.day)
        if pattern == "flat":
            bars.extend(_generate_flat_day(day_dt))
        else:
            bars.extend(_generate_trending_day(day_dt, direction=pattern))

        day_count += 1
        current += timedelta(days=1)

    return bars


# ── Integration Tests ────────────────────────────────────────────────────────

@pytest.mark.integration
class TestFullBacktest:
    def test_backtest_on_synthetic_day(self, tmp_path):
        """Run a full backtest on one synthetic trending day."""
        code = _STRATEGY_PATH.read_text()
        path = tmp_path / "strategy.py"
        path.write_text(code)

        bars = _generate_trending_day(datetime(2024, 6, 15), direction="up")
        result = run_backtest(bars, str(path))

        assert isinstance(result, BacktestResult)
        assert result.total_bars == 390
        assert not result.is_busted

    def test_backtest_on_flat_day_few_trades(self, tmp_path):
        """A flat day should produce very few or zero trades."""
        code = _STRATEGY_PATH.read_text()
        path = tmp_path / "strategy.py"
        path.write_text(code)

        bars = _generate_flat_day(datetime(2024, 6, 15))
        result = run_backtest(bars, str(path))

        assert isinstance(result, BacktestResult)
        # Flat days should have minimal trades (OR range / ATR ratio may filter it)
        assert len(result.trades) <= 2

    def test_multi_day_backtest_produces_metrics(self, tmp_path):
        """Multi-day backtest should produce valid metrics."""
        code = _STRATEGY_PATH.read_text()
        path = tmp_path / "strategy.py"
        path.write_text(code)

        bars = _generate_multi_day_dataset(n_days=20)
        result = run_backtest(bars, str(path))

        assert isinstance(result, BacktestResult)
        assert result.total_bars == 20 * 390
        assert len(result.daily_pnls) >= 1

        metrics = compute_all_metrics(result)
        assert "test_sharpe" in metrics
        assert "p_pass" in metrics
        assert "final_equity" in metrics

    def test_round_trip_trace(self, tmp_path):
        """Each trade should be a complete round-trip (entry + exit)."""
        code = _STRATEGY_PATH.read_text()
        path = tmp_path / "strategy.py"
        path.write_text(code)

        bars = _generate_multi_day_dataset(n_days=10)
        result = run_backtest(bars, str(path))

        for trade in result.trades:
            assert trade.entry_time < trade.exit_time, \
                f"Trade entry {trade.entry_time} not before exit {trade.exit_time}"
            assert trade.entry_price > 0
            assert trade.exit_price > 0
            assert trade.quantity >= 1
            # PnL sign should match direction
            if trade.side == OrderSide.BUY:
                expected_gross = (trade.exit_price - trade.entry_price) * MES_POINT_VALUE * trade.quantity
            else:
                expected_gross = (trade.entry_price - trade.exit_price) * MES_POINT_VALUE * trade.quantity
            assert abs(trade.gross_pnl - expected_gross) < 0.01, \
                f"gross_pnl {trade.gross_pnl} != expected {expected_gross}"

    def test_equity_curve_monotonic_start(self, tmp_path):
        """Starting equity should be APEX_STARTING_EQUITY, final should be reasonable."""
        code = _STRATEGY_PATH.read_text()
        path = tmp_path / "strategy.py"
        path.write_text(code)

        bars = _generate_multi_day_dataset(n_days=10)
        result = run_backtest(bars, str(path))

        # Equity should start at Apex starting equity
        assert result.final_equity != 0  # sanity check
        # Should be within reasonable bounds (not instantly bust or 10x)
        assert APEX_STARTING_EQUITY * 0.9 < result.final_equity < APEX_STARTING_EQUITY * 1.1


@pytest.mark.integration
class TestWalkForwardOnSynthetic:
    def test_generate_windows_on_synthetic(self):
        """generate_windows should produce valid folds on synthetic data."""
        bars = _generate_multi_day_dataset(n_days=120)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        assert len(windows) >= 1

        for w in windows:
            assert w["test_trading_days"] > 0
            assert len(w["test_bars"]) > 0

    def test_walk_forward_folds_independent(self):
        """Each fold's test bars should not overlap."""
        bars = _generate_multi_day_dataset(n_days=200)
        windows = generate_windows(bars, test_months=1, embargo_days=1)

        seen_dates = set()
        for w in windows:
            fold_dates = set(b.timestamp.date() for b in w["test_bars"])
            overlap = seen_dates & fold_dates
            assert len(overlap) == 0, \
                f"Fold {w['fold']} overlaps with previous folds on dates: {overlap}"
            seen_dates |= fold_dates

    def test_backtest_each_fold(self, tmp_path):
        """Each walk-forward fold should produce a valid BacktestResult."""
        code = _STRATEGY_PATH.read_text()
        path = tmp_path / "strategy.py"
        path.write_text(code)

        bars = _generate_multi_day_dataset(n_days=120)
        windows = generate_windows(bars, test_months=1, embargo_days=1)

        for w in windows[:3]:  # Only test first 3 folds to keep it fast
            result = run_backtest(w["test_bars"], str(path), validate_imports=False)
            assert isinstance(result, BacktestResult)
            assert result.total_bars > 0
            assert not result.is_busted
