"""STR-004: Intraday Momentum Breakout with pullback entry."""

from datetime import time

from engine.types import Bar, Order, OrderSide, OrderType, Fill, AccountState
from strategies.base import EventStrategy
from strategies.indicators import IncrementalATR, IncrementalVWAP, RollingWindow


def _tick_align(price: float) -> float:
    return round(price * 4) / 4


class MomentumBreakout(EventStrategy):
    strategy_id = "STR-004"
    name = "Momentum Breakout"
    category = "momentum"
    hypothesis = "Strong opening momentum followed by a measured pullback offers high-probability continuation entries."
    source_papers = "Gao et al. 2018, Zarattini et al. 2024"

    def __init__(
        self,
        momentum_start_time=time(9, 30),
        momentum_end_time=time(10, 0),
        entry_end_time=time(11, 0),
        min_momentum_score=1.0,
        pullback_pct_min=0.30,
        pullback_pct_max=0.60,
        atr_stop_multiplier=1.5,
        target_rr=2.0,
        atr_period=14,
        volume_confirmation=1.2,
        volume_lookback=20,
        max_contracts=8,
        max_trades_per_day=2,
    ):
        self.momentum_start_time = momentum_start_time
        self.momentum_end_time = momentum_end_time
        self.entry_end_time = entry_end_time
        self.min_momentum_score = min_momentum_score
        self.pullback_pct_min = pullback_pct_min
        self.pullback_pct_max = pullback_pct_max
        self.atr_stop_multiplier = atr_stop_multiplier
        self.target_rr = target_rr
        self.volume_confirmation = volume_confirmation
        self.max_contracts = max_contracts
        self.max_trades_per_day = max_trades_per_day

        self.atr = IncrementalATR(atr_period)
        self.vwap = IncrementalVWAP()
        self.vol_window = RollingWindow(volume_lookback)

        self.trade_counter = 0
        self._reset_daily()

    def _reset_daily(self):
        self.first_close = None
        self.last_close = None
        self.range_high = None
        self.range_low = None
        self.momentum_volume = 0
        self.momentum_bars = 0
        self.momentum_computed = False
        self.momentum_direction = None  # "long" or "short"
        self.momentum_score = 0.0
        self.pullback_detected = False
        self.pullback_extreme = None
        self.trades_today = 0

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

    def on_bar(self, bar: Bar, account: AccountState) -> list[Order]:
        atr = self.atr.update(bar)
        vwap_val = self.vwap.update(bar)
        self.vol_window.append(bar.volume)

        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp

        # Phase 1: Accumulate momentum window (9:30 - 10:00)
        if self.momentum_start_time <= bar_time < self.momentum_end_time:
            if self.first_close is None:
                self.first_close = bar.close
            self.last_close = bar.close
            self.range_high = max(self.range_high, bar.high) if self.range_high is not None else bar.high
            self.range_low = min(self.range_low, bar.low) if self.range_low is not None else bar.low
            self.momentum_volume += bar.volume
            self.momentum_bars += 1
            return []

        # Phase 2: Compute momentum at 10:00
        if not self.momentum_computed and bar_time >= self.momentum_end_time:
            self.momentum_computed = True
            if self.first_close is None or atr <= 0:
                return []
            self.momentum_score = (self.last_close - self.first_close) / atr
            if abs(self.momentum_score) >= self.min_momentum_score:
                self.momentum_direction = "long" if self.momentum_score > 0 else "short"
            else:
                self.momentum_direction = None

        # Phase 3: Look for pullback entry (10:00 - 11:00)
        if (self.momentum_direction is not None
                and self.momentum_end_time <= bar_time < self.entry_end_time
                and self.range_high is not None and self.range_low is not None):

            range_size = self.range_high - self.range_low
            if range_size <= 0:
                return []

            if self.trades_today >= self.max_trades_per_day or account.position.quantity != 0:
                return []

            # Volume confirmation
            avg_vol = self.vol_window.mean()
            if avg_vol > 0 and self.momentum_bars > 0:
                avg_momentum_vol = self.momentum_volume / self.momentum_bars
                vol_ratio = avg_momentum_vol / avg_vol
                if vol_ratio < self.volume_confirmation:
                    return []

            qty = min(self.max_contracts, 1)

            if self.momentum_direction == "long":
                pullback_depth = (self.range_high - bar.low) / range_size
                if self.pullback_pct_min <= pullback_depth <= self.pullback_pct_max:
                    self.pullback_detected = True
                    self.pullback_extreme = min(
                        self.pullback_extreme, bar.low
                    ) if self.pullback_extreme is not None else bar.low

                if self.pullback_detected and bar.close > bar.open and bar.high > (
                        self.pullback_extreme + range_size * 0.1 if self.pullback_extreme else 0):
                    stop_dist = self.atr_stop_multiplier * atr
                    stop = bar.close - stop_dist
                    target = bar.close + stop_dist * self.target_rr
                    self.pullback_detected = False
                    self.pullback_extreme = None
                    return self._make_bracket(OrderSide.BUY, qty, stop, target, "mbo_long")

            elif self.momentum_direction == "short":
                pullback_depth = (bar.high - self.range_low) / range_size
                if self.pullback_pct_min <= pullback_depth <= self.pullback_pct_max:
                    self.pullback_detected = True
                    self.pullback_extreme = max(
                        self.pullback_extreme, bar.high
                    ) if self.pullback_extreme is not None else bar.high

                if self.pullback_detected and bar.close < bar.open and bar.low < (
                        self.pullback_extreme - range_size * 0.1 if self.pullback_extreme else float('inf')):
                    stop_dist = self.atr_stop_multiplier * atr
                    stop = bar.close + stop_dist
                    target = bar.close - stop_dist * self.target_rr
                    self.pullback_detected = False
                    self.pullback_extreme = None
                    return self._make_bracket(OrderSide.SELL, qty, stop, target, "mbo_short")

        return []

    def get_parameters(self) -> dict:
        return {
            "min_momentum_score": self.min_momentum_score,
            "pullback_pct_min": self.pullback_pct_min,
            "pullback_pct_max": self.pullback_pct_max,
            "atr_stop_multiplier": self.atr_stop_multiplier,
            "target_rr": self.target_rr,
            "volume_confirmation": self.volume_confirmation,
            "max_trades_per_day": self.max_trades_per_day,
        }
