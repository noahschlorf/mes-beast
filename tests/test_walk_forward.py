"""Tests for walk_forward.py — window generation, embargo, and structural properties."""

import pytest
from datetime import datetime, date, timedelta

from engine.types import Bar
from evaluation.walk_forward import generate_windows, MIN_TRAIN_MULTIPLIER, _count_experiments


def _make_bars_multi_day(n_days, bars_per_day=390, start_date=date(2024, 1, 2)):
    """Create n_days worth of synthetic bars, skipping weekends."""
    bars = []
    current_date = start_date
    for day_idx in range(n_days):
        # Skip weekends
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)
        for bar_i in range(bars_per_day):
            dt = datetime(current_date.year, current_date.month, current_date.day,
                          9, 30) + timedelta(minutes=bar_i)
            price = 5700.0 + day_idx * 0.5
            bars.append(Bar(
                timestamp=dt, open=price, high=price + 1.0, low=price - 1.0,
                close=price + 0.25, volume=1000, vwap=price, bar_count=100,
            ))
        current_date += timedelta(days=1)
    return bars


class TestGenerateWindows:
    def test_returns_list_of_dicts(self):
        """Each window should be a dict with expected keys."""
        bars = _make_bars_multi_day(120)  # ~6 months of data
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        assert isinstance(windows, list)
        if windows:
            w = windows[0]
            assert "fold" in w
            assert "train_end_date" in w
            assert "test_start_date" in w
            assert "test_end_date" in w
            assert "test_bars" in w
            assert "test_trading_days" in w

    def test_no_overlap_between_train_and_test(self):
        """Train end date must be strictly before test start date."""
        bars = _make_bars_multi_day(120)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        for w in windows:
            assert w["train_end_date"] < w["test_start_date"], \
                f"Fold {w['fold']}: train_end {w['train_end_date']} >= test_start {w['test_start_date']}"

    def test_embargo_gap_exists(self):
        """There should be at least 1 trading day gap between train and test."""
        bars = _make_bars_multi_day(120)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        from data.splits import get_unique_dates
        all_dates = get_unique_dates(bars)
        for w in windows:
            train_end_idx = all_dates.index(w["train_end_date"])
            test_start_idx = all_dates.index(w["test_start_date"])
            gap = test_start_idx - train_end_idx
            assert gap >= 2, (  # at least 1 embargo day means gap >= 2 indices
                f"Fold {w['fold']}: gap={gap}, expected >= 2"
            )

    def test_no_overlap_between_consecutive_test_windows(self):
        """Consecutive test windows should not share dates."""
        bars = _make_bars_multi_day(200)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        for i in range(1, len(windows)):
            prev_end = windows[i - 1]["test_end_date"]
            curr_start = windows[i]["test_start_date"]
            assert prev_end < curr_start, \
                f"Fold {windows[i]['fold']}: test overlaps with previous fold"

    def test_min_train_multiplier_respected(self):
        """Train length should be at least MIN_TRAIN_MULTIPLIER * test length."""
        bars = _make_bars_multi_day(200)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        from data.splits import get_unique_dates
        all_dates = get_unique_dates(bars)
        for w in windows:
            # Train runs from date 0 to train_end_date
            train_end_idx = all_dates.index(w["train_end_date"])
            train_length = train_end_idx + 1  # dates from 0 to train_end_idx inclusive
            test_length = w["test_trading_days"]
            assert train_length >= MIN_TRAIN_MULTIPLIER * test_length * 0.9, \
                f"Fold {w['fold']}: train={train_length}d but test={test_length}d"

    def test_test_bars_within_test_dates(self):
        """All test bars should have timestamps within declared test date range."""
        bars = _make_bars_multi_day(120)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        for w in windows:
            for b in w["test_bars"]:
                bar_date = b.timestamp.date()
                assert w["test_start_date"] <= bar_date <= w["test_end_date"], \
                    f"Fold {w['fold']}: bar date {bar_date} outside test range"

    def test_folds_numbered_sequentially(self):
        """Fold numbers should be 1, 2, 3, ... ."""
        bars = _make_bars_multi_day(200)
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        if windows:
            assert windows[0]["fold"] == 1
            for i in range(1, len(windows)):
                assert windows[i]["fold"] > windows[i - 1]["fold"]

    def test_too_few_bars_produces_no_windows(self):
        """With very little data, should produce zero windows."""
        bars = _make_bars_multi_day(10)  # Only 10 days — not enough
        windows = generate_windows(bars, test_months=1, embargo_days=1)
        assert windows == []

    def test_larger_test_months_produces_fewer_windows(self):
        """Doubling test_months should roughly halve the number of windows."""
        bars = _make_bars_multi_day(300)
        w1 = generate_windows(bars, test_months=1, embargo_days=1)
        w2 = generate_windows(bars, test_months=2, embargo_days=1)
        assert len(w2) < len(w1)


class TestCountExperiments:
    def test_returns_at_least_one(self, tmp_path, monkeypatch):
        """With no TSV files, should return 1 as minimum."""
        monkeypatch.setattr("evaluation.walk_forward.PROJECT_ROOT", tmp_path)
        assert _count_experiments() >= 1

    def test_counts_tsv_rows(self, tmp_path, monkeypatch):
        """Should count non-header rows in results_wf.tsv."""
        monkeypatch.setattr("evaluation.walk_forward.PROJECT_ROOT", tmp_path)
        tsv = tmp_path / "results_wf.tsv"
        tsv.write_text("header\nrow1\nrow2\nrow3\n")
        assert _count_experiments() == 3
