"""Tests for data/splits.py — temporal splitting, chronological validation."""

import pytest
from datetime import datetime, timedelta

from engine.types import Bar
from data.splits import temporal_split, get_unique_dates, split_by_dates


def _make_bars(n, start=None, interval_minutes=1):
    """Create n chronologically ordered bars."""
    if start is None:
        start = datetime(2024, 1, 2, 9, 30)
    bars = []
    for i in range(n):
        ts = start + timedelta(minutes=i * interval_minutes)
        bars.append(Bar(
            timestamp=ts, open=5700.0, high=5701.0, low=5699.0,
            close=5700.0, volume=1000, vwap=5700.0, bar_count=100,
        ))
    return bars


class TestTemporalSplit:
    def test_60_20_20_ratios(self):
        bars = _make_bars(1000)
        result = temporal_split(bars)
        assert len(result.train_bars) == 600
        assert len(result.test_bars) == 200
        assert len(result.val_bars) == 200

    def test_no_overlap(self):
        """Train, test, and val should have no overlapping bars."""
        bars = _make_bars(100)
        result = temporal_split(bars)
        train_set = set(id(b) for b in result.train_bars)
        test_set = set(id(b) for b in result.test_bars)
        val_set = set(id(b) for b in result.val_bars)
        assert len(train_set & test_set) == 0
        assert len(test_set & val_set) == 0
        assert len(train_set & val_set) == 0

    def test_all_bars_accounted_for(self):
        bars = _make_bars(100)
        result = temporal_split(bars)
        total = len(result.train_bars) + len(result.test_bars) + len(result.val_bars)
        assert total == 100

    def test_chronological_order_preserved(self):
        """Last train bar should be before first test bar, etc."""
        bars = _make_bars(100)
        result = temporal_split(bars)
        assert result.train_bars[-1].timestamp < result.test_bars[0].timestamp
        assert result.test_bars[-1].timestamp < result.val_bars[0].timestamp

    def test_custom_fractions(self):
        bars = _make_bars(100)
        result = temporal_split(bars, train_frac=0.5, test_frac=0.3, val_frac=0.2)
        assert len(result.train_bars) == 50
        assert len(result.test_bars) == 30

    def test_fractions_must_sum_to_one(self):
        bars = _make_bars(100)
        with pytest.raises(ValueError, match="sum to 1"):
            temporal_split(bars, train_frac=0.5, test_frac=0.5, val_frac=0.5)

    def test_empty_bars_raises(self):
        with pytest.raises(ValueError, match="No bars"):
            temporal_split([])

    def test_unsorted_bars_raises(self):
        """Bug fix validation: unsorted bars should always be caught."""
        bars = _make_bars(200)
        # Swap bar 150 with bar 50 (would have been missed with min(100, len) bug)
        bad_bars = list(bars)
        bad_bars[50], bad_bars[150] = bad_bars[150], bad_bars[50]
        with pytest.raises(ValueError, match="not sorted"):
            temporal_split(bad_bars)

    def test_chronological_check_scans_all_bars(self):
        """Regression test: the old bug only checked first 100 bars.
        This verifies the fix scans ALL bars."""
        bars = _make_bars(500)
        bad_bars = list(bars)
        # Swap bars way past index 100
        bad_bars[300], bad_bars[400] = bad_bars[400], bad_bars[300]
        with pytest.raises(ValueError, match="not sorted"):
            temporal_split(bad_bars)

    def test_date_boundaries_populated(self):
        bars = _make_bars(100)
        result = temporal_split(bars)
        assert result.train_start is not None
        assert result.train_end is not None
        assert result.test_start is not None
        assert result.val_end is not None


class TestGetUniqueDates:
    def test_single_day(self):
        bars = _make_bars(390)  # one full day
        dates = get_unique_dates(bars)
        assert len(dates) == 1

    def test_multi_day(self):
        bars = _make_bars(390, start=datetime(2024, 1, 2, 9, 30))
        bars2 = _make_bars(390, start=datetime(2024, 1, 3, 9, 30))
        dates = get_unique_dates(bars + bars2)
        assert len(dates) == 2

    def test_sorted(self):
        bars = _make_bars(390, start=datetime(2024, 1, 3, 9, 30))
        bars2 = _make_bars(390, start=datetime(2024, 1, 2, 9, 30))
        dates = get_unique_dates(bars + bars2)
        assert dates == sorted(dates)


class TestSplitByDates:
    def test_basic_split(self):
        bars1 = _make_bars(10, start=datetime(2024, 1, 2, 9, 30))
        bars2 = _make_bars(10, start=datetime(2024, 1, 3, 9, 30))
        bars3 = _make_bars(10, start=datetime(2024, 1, 4, 9, 30))
        all_bars = bars1 + bars2 + bars3
        from datetime import date
        result = split_by_dates(all_bars,
                                 train_end_date=date(2024, 1, 2),
                                 test_end_date=date(2024, 1, 3))
        assert len(result.train_bars) == 10
        assert len(result.test_bars) == 10
        assert len(result.val_bars) == 10
