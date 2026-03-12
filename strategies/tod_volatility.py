"""STR-005: Time-of-Day Volatility Exploitation."""

from collections import deque
from datetime import time

from engine.types import Bar, Order, OrderSide, OrderType, Fill, AccountState
from strategies.base import EventStrategy
from strategies.indicators import (
    IncrementalATR, IncrementalVWAP, TODATRProfile, DailyATRMedian,
)


def _tick_align(price: float) -> float:
    return round(price * 4) / 4


class TimeOfDayVolatility(EventStrategy):
    strategy_id = "STR-005"
    name = "Time-of-Day Volatility"
    category = "volatility"
    hypothesis = "Volatility is predictably clustered by time of day; trend-follow in high-vol windows and fade in low-vol windows."
    source_papers = "Barardehi & Bernhardt 2025, Andersen et al. 2023"

    def __init__(
        self,
        vol_regime_lookback=20,
        entry_threshold_atr_multiple=1.2,
        atr_period=14,
        trend_stop_atr=1.5,
        trend_target_atr=2.5,
        revert_stop_atr=1.5,
        revert_target_pct=0.7,
        min_vwap_distance_atr=1.5,
        volume_decline_bars=3,
        max_contracts=8,
        max_trades_per_day=3,
    ):
        self.entry_threshold_atr_multiple = entry_threshold_atr_multiple
        self.trend_stop_atr = trend_stop_atr
        self.trend_target_atr = trend_target_atr
        self.revert_stop_atr = revert_stop_atr
        self.revert_target_pct = revert_target_pct
        self.min_vwap_distance_atr = min_vwap_distance_atr
        self.volume_decline_bars = volume_decline_bars
        self.max_contracts = max_contracts
        self.max_trades_per_day = max_trades_per_day

        self.atr = IncrementalATR(atr_period)
        self.vwap = IncrementalVWAP()
        self.tod_profile = TODATRProfile(vol_regime_lookback)
        self.daily_atr_median = DailyATRMedian(vol_regime_lookback)

        self.trade_counter = 0
        self._current_date = None
        self._reset_daily()

    def _reset_daily(self):
        self.trades_today = 0
        self.day_atr_sum = 0.0
        self.day_atr_count = 0
        self.prev_bar_close = None
        self.volume_history: deque = deque(maxlen=10)

    def on_day_start(self, date):
        self._current_date = date
        self._reset_daily()
        self.vwap.reset()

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

    def _volume_declining(self) -> bool:
        if len(self.volume_history) < self.volume_decline_bars:
            return False
        recent = list(self.volume_history)[-self.volume_decline_bars:]
        for i in range(1, len(recent)):
            if recent[i] >= recent[i - 1]:
                return False
        return True

    def on_bar(self, bar: Bar, account: AccountState) -> list[Order]:
        atr = self.atr.update(bar)
        vwap_val = self.vwap.update(bar)
        self.volume_history.append(bar.volume)

        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp

        # Record ATR for time-of-day profile
        if atr > 0 and self._current_date:
            self.tod_profile.record_slot(self._current_date, bar_time, atr)
            self.day_atr_sum += atr
            self.day_atr_count += 1

        if atr <= 0 or self.prev_bar_close is None:
            self.prev_bar_close = bar.close
            return []

        if self.trades_today >= self.max_trades_per_day or account.position.quantity != 0:
            self.prev_bar_close = bar.close
            return []

        # Get historical ATR for this time slot
        hist_atr = self.tod_profile.get_historical_atr(bar_time)
        atr_ratio = atr / hist_atr if hist_atr > 0 else 1.0

        qty = min(self.max_contracts, 1)
        orders: list[Order] = []

        # Mode 1: Trend following (9:30 - 10:30)
        if time(9, 30) <= bar_time < time(10, 30):
            if atr_ratio >= self.entry_threshold_atr_multiple:
                move = bar.close - self.prev_bar_close
                if abs(move) > 0:
                    if move > 0:
                        stop = bar.close - self.trend_stop_atr * atr
                        target = bar.close + self.trend_target_atr * atr
                        orders = self._make_bracket(OrderSide.BUY, qty, stop, target, "tod_trend_long")
                    else:
                        stop = bar.close + self.trend_stop_atr * atr
                        target = bar.close - self.trend_target_atr * atr
                        orders = self._make_bracket(OrderSide.SELL, qty, stop, target, "tod_trend_short")

        # Mode 2: Mean reversion (11:00 - 14:00)
        elif time(11, 0) <= bar_time < time(14, 0):
            vwap_dist = abs(bar.close - vwap_val) / atr if atr > 0 else 0
            inv_threshold = 1.0 / self.entry_threshold_atr_multiple if self.entry_threshold_atr_multiple > 0 else 0.8

            if (vwap_dist >= self.min_vwap_distance_atr
                    and atr_ratio < inv_threshold
                    and self._volume_declining()):
                target_dist = abs(bar.close - vwap_val) * self.revert_target_pct
                if bar.close > vwap_val:
                    stop = bar.close + self.revert_stop_atr * atr
                    target = bar.close - target_dist
                    orders = self._make_bracket(OrderSide.SELL, qty, stop, target, "tod_revert_short")
                else:
                    stop = bar.close - self.revert_stop_atr * atr
                    target = bar.close + target_dist
                    orders = self._make_bracket(OrderSide.BUY, qty, stop, target, "tod_revert_long")

        self.prev_bar_close = bar.close
        return orders

    def get_parameters(self) -> dict:
        return {
            "entry_threshold_atr_multiple": self.entry_threshold_atr_multiple,
            "trend_stop_atr": self.trend_stop_atr,
            "trend_target_atr": self.trend_target_atr,
            "revert_stop_atr": self.revert_stop_atr,
            "revert_target_pct": self.revert_target_pct,
            "max_trades_per_day": self.max_trades_per_day,
        }
