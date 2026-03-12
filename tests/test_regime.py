"""Tests for regime.py — market regime classification."""

import pytest
from datetime import datetime, timedelta

from engine.types import Bar
from evaluation.regime import tag_regime, regime_summary, _compute_regime_stats


def _make_bars_trend(start_price, end_price, n_days=20, bars_per_day=390):
    """Create bars with a smooth trend from start_price to end_price."""
    bars = []
    total_bars = n_days * bars_per_day
    for i in range(total_bars):
        day_idx = i // bars_per_day
        bar_in_day = i % bars_per_day
        dt = datetime(2024, 6, 1 + day_idx, 9, 30) + timedelta(minutes=bar_in_day)
        price = start_price + (end_price - start_price) * (i / total_bars)
        bars.append(Bar(
            timestamp=dt, open=price, high=price + 0.5,
            low=price - 0.5, close=price, volume=1000,
            vwap=price, bar_count=100,
        ))
    return bars


class TestTagRegime:
    def test_bull_regime(self):
        """Strong uptrend should be classified as 'bull'."""
        bars = _make_bars_trend(5500, 5800, n_days=20)
        assert tag_regime(bars) == "bull"

    def test_bear_regime(self):
        """Strong downtrend should be classified as 'bear'."""
        bars = _make_bars_trend(5800, 5500, n_days=20)
        assert tag_regime(bars) == "bear"

    def test_chop_regime(self):
        """Flat market should be classified as 'chop'."""
        bars = _make_bars_trend(5700, 5700, n_days=20)
        assert tag_regime(bars) == "chop"

    def test_few_bars_returns_chop(self):
        """Less than 2 bars should default to 'chop'."""
        bar = Bar(timestamp=datetime(2024, 6, 1, 10, 0), open=5700,
                  high=5701, low=5699, close=5700, volume=1000,
                  vwap=5700, bar_count=100)
        assert tag_regime([bar]) == "chop"

    def test_empty_bars_returns_chop(self):
        assert tag_regime([]) == "chop"

    def test_returns_valid_string(self):
        bars = _make_bars_trend(5700, 5750, n_days=10)
        result = tag_regime(bars)
        assert result in ("bull", "bear", "chop")


class TestRegimeSummary:
    def test_returns_required_keys(self):
        bars = _make_bars_trend(5700, 5750, n_days=10)
        summary = regime_summary(bars)
        assert "regime" in summary
        assert "cumulative_return_pct" in summary
        assert "annualized_vol_pct" in summary
        assert "trading_days" in summary

    def test_summary_regime_matches_tag(self):
        """regime_summary's 'regime' should match tag_regime."""
        bars = _make_bars_trend(5500, 5800, n_days=20)
        summary = regime_summary(bars)
        assert summary["regime"] == tag_regime(bars)

    def test_bull_has_positive_return(self):
        bars = _make_bars_trend(5500, 5800, n_days=20)
        summary = regime_summary(bars)
        assert summary["cumulative_return_pct"] > 0

    def test_bear_has_negative_return(self):
        bars = _make_bars_trend(5800, 5500, n_days=20)
        summary = regime_summary(bars)
        assert summary["cumulative_return_pct"] < 0


class TestComputeRegimeStats:
    def test_returns_dict(self):
        bars = _make_bars_trend(5700, 5750, n_days=5)
        stats = _compute_regime_stats(bars)
        assert isinstance(stats, dict)
        assert "regime" in stats
        assert "cum_return" in stats

    def test_n_days_correct(self):
        bars = _make_bars_trend(5700, 5750, n_days=10)
        stats = _compute_regime_stats(bars)
        assert stats["n_days"] == 10
