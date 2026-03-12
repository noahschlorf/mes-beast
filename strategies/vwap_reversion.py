"""STR-002: VWAP Mean Reversion with exhaustion filter."""

from collections import deque
from datetime import time

from engine.types import Bar, Order, OrderSide, OrderType, Fill, AccountState
from strategies.base import EventStrategy
from strategies.indicators import IncrementalATR, IncrementalVWAP


def _tick_align(price: float) -> float:
    return round(price * 4) / 4


class VWAPReversion(EventStrategy):
    strategy_id = "STR-002"
    name = "VWAP Mean Reversion"
    category = "mean_reversion"
    hypothesis = "Overextended moves away from VWAP with exhaustion candles revert to the mean."
    source_papers = "Zarattini & Aziz 2023, Safari & Schmidhuber 2025"

    def __init__(
        self,
        min_vwap_distance_atr=1.5,
        max_vwap_distance_atr=4.0,
        reversal_candle_body_ratio=0.5,
        atr_stop_multiplier=1.5,
        atr_period=14,
        volume_decline_bars=3,
        max_contracts=8,
        max_trades_per_day=3,
    ):
        self.min_vwap_distance_atr = min_vwap_distance_atr
        self.max_vwap_distance_atr = max_vwap_distance_atr
        self.reversal_candle_body_ratio = reversal_candle_body_ratio
        self.atr_stop_multiplier = atr_stop_multiplier
        self.volume_decline_bars = volume_decline_bars
        self.max_contracts = max_contracts
        self.max_trades_per_day = max_trades_per_day

        self.atr = IncrementalATR(atr_period)
        self.vwap = IncrementalVWAP()

        self.trade_counter = 0
        self._reset_daily()

    def _reset_daily(self):
        self.trades_today = 0
        self.volume_history: deque = deque(maxlen=10)
        self.prev_close = None
        self.prev_vwap = None

    def on_day_start(self, date):
        self._reset_daily()
        self.vwap.reset()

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

        # Skip outside trading window
        if bar_time < time(9, 45) or bar_time >= time(15, 30):
            self.prev_close = bar.close
            self.prev_vwap = vwap_val
            return []

        if atr <= 0 or self.prev_close is None:
            self.prev_close = bar.close
            self.prev_vwap = vwap_val
            return []

        if self.trades_today >= self.max_trades_per_day or account.position.quantity != 0:
            self.prev_close = bar.close
            self.prev_vwap = vwap_val
            return []

        # Use previous bar for signal
        vwap_distance = abs(self.prev_close - self.prev_vwap) / atr if self.prev_vwap else 0

        if not (self.min_vwap_distance_atr <= vwap_distance <= self.max_vwap_distance_atr):
            self.prev_close = bar.close
            self.prev_vwap = vwap_val
            return []

        # Reversal candle check on current bar
        bar_range = bar.high - bar.low
        body = abs(bar.close - bar.open)
        if bar_range <= 0 or (body / bar_range) >= self.reversal_candle_body_ratio:
            self.prev_close = bar.close
            self.prev_vwap = vwap_val
            return []

        # Volume declining
        if not self._volume_declining():
            self.prev_close = bar.close
            self.prev_vwap = vwap_val
            return []

        qty = min(self.max_contracts, 1)
        stop_dist = self.atr_stop_multiplier * atr
        target_dist = abs(self.prev_close - self.prev_vwap)
        orders = []

        if self.prev_close > self.prev_vwap:
            # SHORT toward VWAP
            stop = bar.close + stop_dist
            target = bar.close - target_dist
            orders = self._make_bracket(OrderSide.SELL, qty, stop, target, "vwap_short")
        else:
            # LONG toward VWAP
            stop = bar.close - stop_dist
            target = bar.close + target_dist
            orders = self._make_bracket(OrderSide.BUY, qty, stop, target, "vwap_long")

        self.prev_close = bar.close
        self.prev_vwap = vwap_val
        return orders

    def get_parameters(self) -> dict:
        return {
            "min_vwap_distance_atr": self.min_vwap_distance_atr,
            "max_vwap_distance_atr": self.max_vwap_distance_atr,
            "reversal_candle_body_ratio": self.reversal_candle_body_ratio,
            "atr_stop_multiplier": self.atr_stop_multiplier,
            "volume_decline_bars": self.volume_decline_bars,
            "max_trades_per_day": self.max_trades_per_day,
        }
