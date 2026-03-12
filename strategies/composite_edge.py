"""STR-006: Composite Multi-Signal Ensemble."""

from datetime import time

from engine.types import Bar, Order, OrderSide, OrderType, Fill, AccountState
from strategies.base import EventStrategy
from strategies.indicators import (
    IncrementalATR, IncrementalVWAP, OpeningRangeTracker,
    RollingWindow, DailyATRMedian, TODATRProfile,
)


def _tick_align(price: float) -> float:
    return round(price * 4) / 4


def _clip(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


class CompositeEdge(EventStrategy):
    strategy_id = "STR-006"
    name = "Composite Edge"
    category = "ensemble"
    hypothesis = "Combining multiple orthogonal signals into a weighted composite improves signal quality and risk-adjusted returns."
    source_papers = "Synthesis: P003, P010, P014, P016, P021, P024, P025, P028"

    def __init__(
        self,
        signal_weights=None,
        entry_threshold=0.5,
        min_signals_active=3,
        or_end_time=time(9, 45),
        atr_period=14,
        stop_atr_multiplier=1.5,
        target_atr_multiplier=2.5,
        volume_lookback=20,
        vol_regime_lookback=20,
        max_contracts=8,
        max_trades_per_day=3,
    ):
        self.signal_weights = signal_weights or {
            "vwap_position": 1.0,
            "or_direction": 1.0,
            "volume_signal": 1.0,
            "atr_regime": 1.0,
            "tod_bias": 1.0,
            "dow_filter": 0.5,
        }
        self.entry_threshold = entry_threshold
        self.min_signals_active = min_signals_active
        self.stop_atr_multiplier = stop_atr_multiplier
        self.target_atr_multiplier = target_atr_multiplier
        self.max_contracts = max_contracts
        self.max_trades_per_day = max_trades_per_day

        self.atr = IncrementalATR(atr_period)
        self.vwap = IncrementalVWAP()
        self.or_tracker = OpeningRangeTracker(or_end_time)
        self.vol_window = RollingWindow(volume_lookback)
        self.daily_atr_median = DailyATRMedian(vol_regime_lookback)
        self.tod_profile = TODATRProfile(vol_regime_lookback)

        self.trade_counter = 0
        self._current_date = None
        self._reset_daily()

    def _reset_daily(self):
        self.trades_today = 0
        self.day_atr_sum = 0.0
        self.day_atr_count = 0
        self.prev_close = None

    def on_day_start(self, date):
        self._current_date = date
        self._reset_daily()
        self.vwap.reset()
        self.or_tracker.reset()

    def on_day_end(self, date):
        if self.day_atr_count > 0:
            avg_atr = self.day_atr_sum / self.day_atr_count
            self.daily_atr_median.end_day(date, avg_atr)
            self.tod_profile.end_day(date)

    def on_fill(self, fill: Fill):
        if "entry" in fill.tag:
            self.trades_today += 1

    def _make_bracket(self, side, qty, stop_price, target_price, prefix):
        self.trade_counter += 1
        oco_id = f"{prefix}_{self.trade_counter}"
        exit_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
        return [
            Order(side=side, order_type=OrderType.MARKET, quantity=qty,
                  tag=f"{prefix}_entry_{self.trade_counter}"),
            Order(side=exit_side, order_type=OrderType.STOP, quantity=qty,
                  stop_price=_tick_align(stop_price),
                  tag=f"{prefix}_stop_{self.trade_counter}", oco_group=oco_id),
            Order(side=exit_side, order_type=OrderType.LIMIT, quantity=qty,
                  limit_price=_tick_align(target_price),
                  tag=f"{prefix}_target_{self.trade_counter}", oco_group=oco_id),
        ]

    def _compute_signals(self, bar: Bar, atr: float, vwap_val: float,
                         or_high: float, or_low: float) -> tuple[dict, int]:
        """Return (signal_scores, active_count). Each score in [-1, +1]."""
        signals = {}
        active = 0
        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp

        # 1. VWAP position
        if vwap_val > 0 and atr > 0:
            raw = (bar.close - vwap_val) / atr / 1.5
            signals["vwap_position"] = _clip(raw)
            active += 1
        else:
            signals["vwap_position"] = 0.0

        # 2. OR direction
        or_range = or_high - or_low
        if or_range > 0:
            or_mid = (or_high + or_low) / 2.0
            raw = (bar.close - or_mid) / (or_range / 2.0)
            signals["or_direction"] = _clip(raw)
            active += 1
        else:
            signals["or_direction"] = 0.0

        # 3. Volume signal
        avg_vol = self.vol_window.mean()
        if avg_vol > 0 and bar.volume > 0.8 * avg_vol:
            vol_strength = min((bar.volume / avg_vol - 0.8) / 0.7, 1.0)
            direction = 1.0 if bar.close >= bar.open else -1.0
            signals["volume_signal"] = _clip(direction * vol_strength)
            active += 1
        else:
            signals["volume_signal"] = 0.0

        # 4. ATR regime
        daily_med = self.daily_atr_median.get_median()
        if daily_med > 0 and atr > 0:
            ratio = atr / daily_med
            if ratio > 1.2:
                # High vol -> momentum, use bar direction
                direction = 1.0 if bar.close > bar.open else -1.0
                signals["atr_regime"] = _clip(direction * min((ratio - 1.2) / 0.5, 1.0))
            elif ratio < 0.8:
                # Low vol -> reversion, fade move from VWAP
                if vwap_val > 0:
                    direction = -1.0 if bar.close > vwap_val else 1.0
                    signals["atr_regime"] = _clip(direction * min((0.8 - ratio) / 0.3, 1.0))
                else:
                    signals["atr_regime"] = 0.0
            else:
                signals["atr_regime"] = 0.0
            if signals["atr_regime"] != 0.0:
                active += 1
        else:
            signals["atr_regime"] = 0.0

        # 5. TOD bias
        if time(9, 30) <= bar_time < time(10, 30):
            # Trend mode: favor direction of move
            direction = 1.0 if bar.close > bar.open else -1.0
            signals["tod_bias"] = _clip(direction * 0.6)
            active += 1
        elif time(11, 0) <= bar_time < time(14, 0):
            # Reversion mode: fade away from VWAP
            if vwap_val > 0 and atr > 0:
                dist = (bar.close - vwap_val) / atr
                signals["tod_bias"] = _clip(-dist * 0.4)
                active += 1
            else:
                signals["tod_bias"] = 0.0
        else:
            signals["tod_bias"] = 0.0

        # 6. DOW filter
        if self._current_date is not None:
            dow = self._current_date.weekday()  # 0=Mon, 4=Fri
            dow_bias = {0: 0.3, 2: 0.1, 4: -0.2}.get(dow, 0.0)
            # Turn-of-month boost (first or last 2 days)
            day = self._current_date.day
            if day <= 2 or day >= 28:
                dow_bias += 0.3
            signals["dow_filter"] = _clip(dow_bias)
            if dow_bias != 0.0:
                active += 1
        else:
            signals["dow_filter"] = 0.0

        return signals, active

    def on_bar(self, bar: Bar, account: AccountState) -> list[Order]:
        atr = self.atr.update(bar)
        vwap_val = self.vwap.update(bar)
        or_high, or_low, or_complete = self.or_tracker.update(bar)
        self.vol_window.append(bar.volume)

        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp

        if atr > 0 and self._current_date:
            self.tod_profile.record_slot(self._current_date, bar_time, atr)
            self.day_atr_sum += atr
            self.day_atr_count += 1

        if not or_complete or atr <= 0:
            self.prev_close = bar.close
            return []

        # Entry window: 9:45 - 15:00
        if bar_time < time(9, 45) or bar_time >= time(15, 0):
            self.prev_close = bar.close
            return []

        if self.trades_today >= self.max_trades_per_day or account.position.quantity != 0:
            self.prev_close = bar.close
            return []

        signals, active_count = self._compute_signals(bar, atr, vwap_val, or_high, or_low)

        if active_count < self.min_signals_active:
            self.prev_close = bar.close
            return []

        # Weighted composite
        composite = 0.0
        for key, score in signals.items():
            composite += score * self.signal_weights.get(key, 0.0)

        qty = min(self.max_contracts, 1)

        if abs(composite) >= self.entry_threshold:
            if composite > 0:
                stop = bar.close - self.stop_atr_multiplier * atr
                target = bar.close + self.target_atr_multiplier * atr
                self.prev_close = bar.close
                return self._make_bracket(OrderSide.BUY, qty, stop, target, "comp_long")
            else:
                stop = bar.close + self.stop_atr_multiplier * atr
                target = bar.close - self.target_atr_multiplier * atr
                self.prev_close = bar.close
                return self._make_bracket(OrderSide.SELL, qty, stop, target, "comp_short")

        self.prev_close = bar.close
        return []

    def get_parameters(self) -> dict:
        return {
            "signal_weights": self.signal_weights,
            "entry_threshold": self.entry_threshold,
            "min_signals_active": self.min_signals_active,
            "stop_atr_multiplier": self.stop_atr_multiplier,
            "target_atr_multiplier": self.target_atr_multiplier,
            "max_trades_per_day": self.max_trades_per_day,
        }
