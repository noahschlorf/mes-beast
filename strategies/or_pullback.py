"""STR-001: Enhanced Opening Range Pullback with ATR-scaled stops and volume confirmation."""

from collections import deque
from datetime import time

from engine.types import Bar, Order, OrderSide, OrderType, Fill, AccountState
from strategies.base import EventStrategy
from strategies.indicators import (
    IncrementalATR, IncrementalVWAP, OpeningRangeTracker, RollingWindow,
)


def _tick_align(price: float) -> float:
    return round(price * 4) / 4


class ORPullback(EventStrategy):
    strategy_id = "STR-001"
    name = "OR Pullback Enhanced"
    category = "opening_range"
    hypothesis = "Breakouts past the opening range with volume confirmation yield directional follow-through."
    source_papers = "Zarattini et al. 2024, Maroy 2025"

    def __init__(
        self,
        or_end_time=time(9, 45),
        noise_boundary_k=0.5,
        volume_confirmation=1.5,
        atr_stop_multiplier=1.5,
        atr_target_multiplier=2.5,
        min_or_range=3.0,
        max_or_range=30.0,
        atr_period=14,
        volume_lookback=20,
        max_contracts=8,
        max_trades_per_day=2,
    ):
        self.or_end_time = or_end_time
        self.noise_boundary_k = noise_boundary_k
        self.volume_confirmation = volume_confirmation
        self.atr_stop_multiplier = atr_stop_multiplier
        self.atr_target_multiplier = atr_target_multiplier
        self.min_or_range = min_or_range
        self.max_or_range = max_or_range
        self.max_contracts = max_contracts
        self.max_trades_per_day = max_trades_per_day

        self.atr = IncrementalATR(atr_period)
        self.vwap = IncrementalVWAP()
        self.or_tracker = OpeningRangeTracker(or_end_time)
        self.vol_window = RollingWindow(volume_lookback)

        self.trade_counter = 0
        self._reset_daily()

    def _reset_daily(self):
        self.broken_up = False
        self.broken_down = False
        self.trades_today = 0
        self.prev_close = None
        self.prev_high = None
        self.prev_low = None
        self.prev_volume = None

    def on_day_start(self, date):
        self._reset_daily()
        self.vwap.reset()
        self.or_tracker.reset()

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

    def on_bar(self, bar: Bar, account: AccountState) -> list[Order]:
        atr = self.atr.update(bar)
        vwap_val = self.vwap.update(bar)
        or_high, or_low, or_complete = self.or_tracker.update(bar)
        self.vol_window.append(bar.volume)

        orders: list[Order] = []
        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp

        if not or_complete or atr <= 0:
            self._save_prev(bar)
            return orders

        # Entry window 9:45 - 14:00
        if bar_time < self.or_end_time or bar_time >= time(14, 0):
            self._save_prev(bar)
            return orders

        or_range = or_high - or_low
        if or_range < self.min_or_range or or_range > self.max_or_range:
            self._save_prev(bar)
            return orders

        if self.trades_today >= self.max_trades_per_day or account.position.quantity != 0:
            self._save_prev(bar)
            return orders

        if self.prev_close is None or not self.vol_window.is_ready():
            self._save_prev(bar)
            return orders

        upper_boundary = or_high + self.noise_boundary_k * atr
        lower_boundary = or_low - self.noise_boundary_k * atr
        avg_vol = self.vol_window.mean()
        prev_vol_ratio = self.prev_volume / avg_vol if avg_vol > 0 else 0

        qty = min(self.max_contracts, 1)

        # LONG breakout
        if (not self.broken_up
                and self.prev_close > upper_boundary
                and self.prev_high > upper_boundary
                and prev_vol_ratio >= self.volume_confirmation):
            self.broken_up = True
            stop = bar.close - self.atr_stop_multiplier * atr
            target = bar.close + self.atr_target_multiplier * atr
            orders = self._make_bracket(OrderSide.BUY, qty, stop, target, "orpb_long")

        # SHORT breakout
        elif (not self.broken_down
              and self.prev_close < lower_boundary
              and self.prev_low < lower_boundary
              and prev_vol_ratio >= self.volume_confirmation):
            self.broken_down = True
            stop = bar.close + self.atr_stop_multiplier * atr
            target = bar.close - self.atr_target_multiplier * atr
            orders = self._make_bracket(OrderSide.SELL, qty, stop, target, "orpb_short")

        self._save_prev(bar)
        return orders

    def _save_prev(self, bar: Bar):
        self.prev_close = bar.close
        self.prev_high = bar.high
        self.prev_low = bar.low
        self.prev_volume = bar.volume

    def get_parameters(self) -> dict:
        return {
            "noise_boundary_k": self.noise_boundary_k,
            "volume_confirmation": self.volume_confirmation,
            "atr_stop_multiplier": self.atr_stop_multiplier,
            "atr_target_multiplier": self.atr_target_multiplier,
            "min_or_range": self.min_or_range,
            "max_or_range": self.max_or_range,
            "max_trades_per_day": self.max_trades_per_day,
        }
