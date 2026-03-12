"""Incremental indicator calculators that work bar-by-bar.

These replace vectorized pandas computations from mes-backtest strategies.
Each class tracks its own state and updates on each bar.
Only stdlib is used — no numpy or pandas.
"""

import math
from collections import deque
from datetime import time, date as date_type
from statistics import median


class IncrementalATR:
    """Wilder's smoothed ATR computed incrementally.

    Uses EMA with alpha = 1/period (Wilder's smoothing).
    During warmup (first `period` bars), uses a simple average.
    """

    def __init__(self, period: int = 14):
        self.period = period
        self.prev_close: float | None = None
        self.current_atr: float = 0.0
        self.bar_count: int = 0
        self._warmup_trs: list[float] = []

    def update(self, bar) -> float:
        """Incorporate a new bar and return the current ATR value."""
        high = bar.high
        low = bar.low
        close = bar.close

        # Compute true range
        if self.prev_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.prev_close),
                abs(low - self.prev_close),
            )

        self.bar_count += 1

        if self.bar_count <= self.period:
            # Warmup phase: accumulate true ranges for simple average
            self._warmup_trs.append(true_range)
            if self.bar_count == self.period:
                self.current_atr = sum(self._warmup_trs) / self.period
            else:
                # Return running simple average during warmup
                self.current_atr = sum(self._warmup_trs) / len(self._warmup_trs)
        else:
            # Wilder's smoothing: ATR = prev_atr * (1 - 1/period) + tr * (1/period)
            alpha = 1.0 / self.period
            self.current_atr = self.current_atr * (1 - alpha) + true_range * alpha

        self.prev_close = close
        return self.current_atr


class IncrementalVWAP:
    """Accumulates typical_price * volume and volume per day, resets daily.

    typical_price = (high + low + close) / 3
    """

    def __init__(self):
        self.cum_tp_vol: float = 0.0
        self.cum_vol: float = 0.0

    def reset(self) -> None:
        """Call on new day to reset accumulators."""
        self.cum_tp_vol = 0.0
        self.cum_vol = 0.0

    def update(self, bar) -> float:
        """Incorporate a new bar and return the current VWAP."""
        typical_price = (bar.high + bar.low + bar.close) / 3.0
        self.cum_tp_vol += typical_price * bar.volume
        self.cum_vol += bar.volume
        if self.cum_vol == 0:
            return 0.0
        return self.cum_tp_vol / self.cum_vol


class OpeningRangeTracker:
    """Tracks OR high/low during the first N minutes of RTH.

    Default opening range ends at 9:45 AM ET.
    """

    def __init__(self, or_end_time: time = time(9, 45)):
        self.or_end_time = or_end_time
        self.or_high: float = -math.inf
        self.or_low: float = math.inf
        self.or_complete: bool = False

    def reset(self) -> None:
        """Call on new day to reset the opening range."""
        self.or_high = -math.inf
        self.or_low = math.inf
        self.or_complete = False

    def update(self, bar) -> tuple[float, float, bool]:
        """Incorporate a new bar and return (or_high, or_low, or_complete).

        Before or_end_time: updates running high/low.
        At/after or_end_time: marks complete, returns frozen values.
        """
        if self.or_complete:
            return (self.or_high, self.or_low, self.or_complete)

        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp

        if bar_time < self.or_end_time:
            self.or_high = max(self.or_high, bar.high)
            self.or_low = min(self.or_low, bar.low)
        else:
            # If we reach or_end_time without any prior bars, use this bar
            if self.or_high == -math.inf:
                self.or_high = bar.high
                self.or_low = bar.low
            self.or_complete = True

        return (self.or_high, self.or_low, self.or_complete)


class RollingWindow:
    """Generic deque-based rolling window for scalars."""

    def __init__(self, size: int):
        self.size = size
        self._data: deque = deque(maxlen=size)

    def append(self, value: float) -> None:
        """Add a value to the window."""
        self._data.append(value)

    def mean(self) -> float:
        """Return the mean of values in the window."""
        if not self._data:
            return 0.0
        return sum(self._data) / len(self._data)

    def is_ready(self) -> bool:
        """True when the window is fully populated."""
        return len(self._data) == self.size

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self):
        return iter(self._data)


class DailyATRMedian:
    """Stores per-day mean ATR, computes rolling N-day median from prior days.

    Excludes the current day when computing the median.
    """

    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        self.daily_atrs: list[tuple[date_type, float]] = []  # (date, avg_atr)

    def end_day(self, date: date_type, avg_atr: float) -> None:
        """Record a day's average ATR."""
        self.daily_atrs.append((date, avg_atr))

    def get_median(self) -> float:
        """Median ATR from prior lookback days (excludes current day)."""
        if not self.daily_atrs:
            return 0.0
        # Use up to lookback most recent entries
        recent = self.daily_atrs[-self.lookback:]
        values = [atr for _, atr in recent]
        if not values:
            return 0.0
        return median(values)


class TODATRProfile:
    """Stores per-day, per-time-slot ATR values.

    Builds rolling average from prior N days only (causal — current day excluded).
    """

    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        # {date: {time_slot: atr_value}}
        self.daily_slot_atr: dict[date_type, dict] = {}
        self._completed_days: list[date_type] = []

    def record_slot(self, date: date_type, time_slot, atr_value: float) -> None:
        """Store one ATR data point for a date and time slot."""
        if date not in self.daily_slot_atr:
            self.daily_slot_atr[date] = {}
        self.daily_slot_atr[date][time_slot] = atr_value

    def end_day(self, date: date_type) -> None:
        """Called at day end. Marks the day as completed for lookback purposes."""
        if date not in self._completed_days:
            self._completed_days.append(date)

    def get_historical_atr(self, time_slot) -> float:
        """Average ATR for this time slot from prior lookback days.

        ONLY uses completed prior days' data (causal). The current day
        is never included.
        """
        # Use only completed days for the lookback window
        prior_days = self._completed_days[-self.lookback:]
        values = []
        for d in prior_days:
            slot_data = self.daily_slot_atr.get(d, {})
            if time_slot in slot_data:
                values.append(slot_data[time_slot])
        if not values:
            return 0.0
        return sum(values) / len(values)
