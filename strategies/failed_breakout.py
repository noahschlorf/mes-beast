"""STR-003: Failed Breakout Fade with volume divergence."""

from datetime import time

from engine.types import Bar, Order, OrderSide, OrderType, Fill, AccountState
from strategies.base import EventStrategy
from strategies.indicators import (
    IncrementalATR, IncrementalVWAP, OpeningRangeTracker, RollingWindow,
)


def _tick_align(price: float) -> float:
    return round(price * 4) / 4


class FailedBreakoutFade(EventStrategy):
    strategy_id = "STR-003"
    name = "Failed Breakout Fade"
    category = "mean_reversion"
    hypothesis = "Breakouts on weak volume that fail back inside the OR are high-probability fade setups."
    source_papers = "Holmberg et al. 2013, Zarattini & Aziz 2023, Schmidhuber 2025"

    def __init__(
        self,
        or_end_time=time(9, 45),
        breakout_threshold_pts=0.5,
        max_bars_to_fail=5,
        volume_ratio_threshold=0.8,
        vwap_filter=True,
        atr_stop_buffer=0.5,
        atr_period=14,
        volume_lookback=20,
        max_contracts=8,
        max_trades_per_day=3,
    ):
        self.or_end_time = or_end_time
        self.breakout_threshold_pts = breakout_threshold_pts
        self.max_bars_to_fail = max_bars_to_fail
        self.volume_ratio_threshold = volume_ratio_threshold
        self.vwap_filter = vwap_filter
        self.atr_stop_buffer = atr_stop_buffer
        self.max_contracts = max_contracts
        self.max_trades_per_day = max_trades_per_day

        self.atr = IncrementalATR(atr_period)
        self.vwap = IncrementalVWAP()
        self.or_tracker = OpeningRangeTracker(or_end_time)
        self.vol_window = RollingWindow(volume_lookback)

        self.trade_counter = 0
        self._reset_daily()

    def _reset_daily(self):
        self.trades_today = 0
        # Each entry: {"direction": "up"|"down", "extreme": float, "bars_since": int}
        self.pending_breakouts: list[dict] = []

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

        if not or_complete or atr <= 0:
            return []

        bar_time = bar.timestamp.time() if hasattr(bar.timestamp, 'time') else bar.timestamp
        if bar_time >= time(15, 0):
            return []

        avg_vol = self.vol_window.mean()
        vol_ratio = bar.volume / avg_vol if avg_vol > 0 else 1.0
        or_mid = (or_high + or_low) / 2.0

        # Detect new breakouts with WEAK volume
        if bar.high > or_high + self.breakout_threshold_pts and vol_ratio < self.volume_ratio_threshold:
            self.pending_breakouts.append({
                "direction": "up",
                "extreme": bar.high,
                "bars_since": 0,
            })
        if bar.low < or_low - self.breakout_threshold_pts and vol_ratio < self.volume_ratio_threshold:
            self.pending_breakouts.append({
                "direction": "down",
                "extreme": bar.low,
                "bars_since": 0,
            })

        orders: list[Order] = []
        remaining = []
        qty = min(self.max_contracts, 1)

        for bo in self.pending_breakouts:
            bo["bars_since"] += 1

            if bo["bars_since"] > self.max_bars_to_fail:
                continue  # expired

            # Check if price has returned inside the OR
            closed_inside = or_low <= bar.close <= or_high

            if not closed_inside:
                # Track extreme
                if bo["direction"] == "up":
                    bo["extreme"] = max(bo["extreme"], bar.high)
                else:
                    bo["extreme"] = min(bo["extreme"], bar.low)
                remaining.append(bo)
                continue

            # Failed breakout detected
            if self.trades_today >= self.max_trades_per_day or account.position.quantity != 0:
                continue

            if bo["direction"] == "up":
                # Upside fail -> SHORT fade
                if self.vwap_filter and bar.close < vwap_val:
                    continue
                stop = bo["extreme"] + self.atr_stop_buffer * atr
                target = max(vwap_val, or_mid)
                if target >= bar.close:
                    continue
                orders = self._make_bracket(OrderSide.SELL, qty, stop, target, "fbo_short")
            else:
                # Downside fail -> LONG fade
                if self.vwap_filter and bar.close > vwap_val:
                    continue
                stop = bo["extreme"] - self.atr_stop_buffer * atr
                target = min(vwap_val, or_mid)
                if target <= bar.close:
                    continue
                orders = self._make_bracket(OrderSide.BUY, qty, stop, target, "fbo_long")

            if orders:
                break  # one trade per bar

        self.pending_breakouts = remaining
        return orders

    def get_parameters(self) -> dict:
        return {
            "breakout_threshold_pts": self.breakout_threshold_pts,
            "max_bars_to_fail": self.max_bars_to_fail,
            "volume_ratio_threshold": self.volume_ratio_threshold,
            "vwap_filter": self.vwap_filter,
            "atr_stop_buffer": self.atr_stop_buffer,
            "max_trades_per_day": self.max_trades_per_day,
        }
