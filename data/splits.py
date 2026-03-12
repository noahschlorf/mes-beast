"""Walk-forward temporal data splits.

Enforces strict chronological ordering — no shuffling, no random sampling.
This is the #1 defense against data leakage in time-series backtesting.

The 60/20/20 split:
  - TRAIN (60%): Agent can see this data during strategy development
  - TEST (20%): prepare.py evaluates on this (agent gets metrics but not data)
  - VALIDATION (20%): Held out for final human review — never touched by agent

Date boundaries are logged so you can verify there's no overlap.
"""

from datetime import date
from typing import NamedTuple

from engine.types import Bar


class SplitResult(NamedTuple):
    """Result of a temporal split."""
    train_bars: list  # list[Bar]
    test_bars: list   # list[Bar]
    val_bars: list    # list[Bar]
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    val_start: date
    val_end: date


def temporal_split(bars: list[Bar],
                   train_frac: float = 0.6,
                   test_frac: float = 0.2,
                   val_frac: float = 0.2) -> SplitResult:
    """
    Split bars into train/test/validation by chronological order.

    Args:
        bars: list of Bar objects, must be sorted chronologically
        train_frac: fraction for training (default 0.6)
        test_frac: fraction for testing (default 0.2)
        val_frac: fraction for validation (default 0.2)

    Returns:
        SplitResult with bars and date boundaries for each split

    Raises:
        ValueError: if fractions don't sum to 1.0, or bars are empty/unsorted
    """
    total = train_frac + test_frac + val_frac
    if abs(total - 1.0) > 0.001:
        raise ValueError(f"Fractions must sum to 1.0, got {total}")

    if not bars:
        raise ValueError("No bars to split")

    # Verify chronological ordering
    for i in range(1, len(bars)):
        if bars[i].timestamp < bars[i-1].timestamp:
            raise ValueError(
                f"Bars not sorted chronologically: "
                f"bar[{i-1}]={bars[i-1].timestamp} > bar[{i}]={bars[i].timestamp}"
            )

    n = len(bars)
    train_end_idx = int(n * train_frac)
    test_end_idx = int(n * (train_frac + test_frac))

    train_bars = bars[:train_end_idx]
    test_bars = bars[train_end_idx:test_end_idx]
    val_bars = bars[test_end_idx:]

    result = SplitResult(
        train_bars=train_bars,
        test_bars=test_bars,
        val_bars=val_bars,
        train_start=train_bars[0].timestamp.date() if train_bars else None,
        train_end=train_bars[-1].timestamp.date() if train_bars else None,
        test_start=test_bars[0].timestamp.date() if test_bars else None,
        test_end=test_bars[-1].timestamp.date() if test_bars else None,
        val_start=val_bars[0].timestamp.date() if val_bars else None,
        val_end=val_bars[-1].timestamp.date() if val_bars else None,
    )

    print(f"  Split: {len(bars)} total bars")
    print(f"    Train: {len(train_bars)} bars ({result.train_start} to {result.train_end})")
    print(f"    Test:  {len(test_bars)} bars ({result.test_start} to {result.test_end})")
    print(f"    Val:   {len(val_bars)} bars ({result.val_start} to {result.val_end})")

    return result


def get_unique_dates(bars: list[Bar]) -> list[date]:
    """Get sorted list of unique trading dates in the bar series."""
    dates = sorted(set(b.timestamp.date() for b in bars))
    return dates


def split_by_dates(bars: list[Bar],
                   train_end_date: date,
                   test_end_date: date) -> SplitResult:
    """
    Split bars at specific date boundaries.

    Useful when you want to control exact split points.
    Train: <= train_end_date
    Test:  > train_end_date AND <= test_end_date
    Val:   > test_end_date
    """
    train_bars = [b for b in bars if b.timestamp.date() <= train_end_date]
    test_bars = [b for b in bars
                 if train_end_date < b.timestamp.date() <= test_end_date]
    val_bars = [b for b in bars if b.timestamp.date() > test_end_date]

    result = SplitResult(
        train_bars=train_bars,
        test_bars=test_bars,
        val_bars=val_bars,
        train_start=train_bars[0].timestamp.date() if train_bars else None,
        train_end=train_bars[-1].timestamp.date() if train_bars else None,
        test_start=test_bars[0].timestamp.date() if test_bars else None,
        test_end=test_bars[-1].timestamp.date() if test_bars else None,
        val_start=val_bars[0].timestamp.date() if val_bars else None,
        val_end=val_bars[-1].timestamp.date() if val_bars else None,
    )

    print(f"  Split by dates:")
    print(f"    Train: {len(train_bars)} bars (to {train_end_date})")
    print(f"    Test:  {len(test_bars)} bars ({train_end_date} to {test_end_date})")
    print(f"    Val:   {len(val_bars)} bars (from {test_end_date})")

    return result
