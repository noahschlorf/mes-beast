"""
Opening Range Breakout v1 — Volatility-Adaptive Baseline

Structural edge: Institutional overnight orders create directional pressure
at the open. The 15-minute opening range captures this energy. Breakouts
from the OR tend to continue because of delta-hedging amplification.

Key differences from VWAP Pullback:
  - Trades BOTH directions (long and short)
  - ATR-based stops/targets (no fixed point values)
  - VWAP used as directional filter, not entry trigger
  - Volatility-adaptive position sizing (constant dollar risk)
"""

import math
from collections import deque
from datetime import time
from engine.types import Bar, Order, OrderSide, OrderType, AccountState


# ── Parameters ────────────────────────────────────────────────────────────────

# Opening range window
OR_END_TIME = time(9, 45)           # 15-minute opening range (9:30-9:44)

# Entry window
TRADE_START_TIME = time(9, 45)
TRADE_END_TIME = time(15, 30)

# Risk management
RISK_PER_TRADE = 150.0              # fixed dollar risk per trade
MES_POINT_VALUE = 5.0
TARGET_MULTIPLE = 1.8               # target = 1.8x OR range from entry
TARGET_MULTIPLE_QUIET = 1.3         # smaller target on quiet days (quicker exits)
STOP_MULTIPLE = 0.75                # stop at 75% of OR range from boundary
STOP_MULTIPLE_QUIET = 1.0           # wider stop when OR/ATR < QUIET_THRESHOLD
QUIET_DAY_THRESHOLD = 0.35          # OR/ATR ratio below this = quiet day
MAX_CONTRACTS = 10

# Filters
MIN_OR_ATR_RATIO = 0.25             # skip if OR range < 25% of ATR (too quiet)
MAX_OR_ATR_RATIO = 1.50             # skip if OR range > 150% of ATR (gap day)
BREAKOUT_BUFFER = 0.15              # require close 15% of OR range beyond boundary

# Anti-tilt
CONSEC_LOSS_THRESHOLD = 5
MAX_TRADES_PER_DAY = 2              # one long, one short max
DAILY_LOSS_LIMIT = -300.0           # stop trading if day PnL below this

# ATR
ATR_PERIOD = 14                     # rolling daily ATR lookback

# Regime filter (counter-trend: skip trades against the prevailing trend)
REGIME_LOOKBACK = 20                # days to measure trend
COUNTER_TREND_THRESHOLD = 0.02      # skip shorts if 20d ret > 2%, longs if < -2%


class Strategy:
    def __init__(self):
        self.current_date = None

        # Opening range tracking
        self.or_high = None
        self.or_low = None
        self.or_complete = False

        # Daily state
        self.traded_long = False
        self.traded_short = False
        self.trades_today = 0
        self.day_high = None
        self.day_low = None

        # ATR tracking (daily ranges)
        self.daily_ranges = deque(maxlen=ATR_PERIOD)

        # Daily close tracking for regime filter
        self.daily_closes = deque(maxlen=REGIME_LOOKBACK + 1)
        self.last_day_close = None

        # Trade tracking
        self.trade_counter = 0
        self.consec_losses = 0
        self.last_entry_price = None
        self.last_entry_side = None

    def _atr(self) -> float:
        """14-day average true range from daily high-low."""
        if not self.daily_ranges:
            return 10.0  # sensible default before we have history
        return sum(self.daily_ranges) / len(self.daily_ranges)

    def _recent_return(self) -> float:
        """Return over REGIME_LOOKBACK daily closes. 0.0 if insufficient data."""
        if len(self.daily_closes) < REGIME_LOOKBACK:
            return 0.0
        old = self.daily_closes[0]
        new = self.daily_closes[-1]
        if old == 0:
            return 0.0
        return (new - old) / old

    def on_bar(self, bar: Bar, account: AccountState) -> list[Order]:
        orders = []
        bar_date = bar.timestamp.date()
        bar_time = bar.timestamp.time()

        # ── New day reset ─────────────────────────────────────────────
        if bar_date != self.current_date:
            # Save previous day's range for ATR and close for regime
            if self.day_high is not None and self.day_low is not None:
                self.daily_ranges.append(self.day_high - self.day_low)
            if self.last_day_close is not None:
                self.daily_closes.append(self.last_day_close)

            self.current_date = bar_date
            self.or_high = None
            self.or_low = None
            self.or_complete = False
            self.traded_long = False
            self.traded_short = False
            self.trades_today = 0
            self.day_high = bar.high
            self.day_low = bar.low

        # ── Track day range for ATR ───────────────────────────────────
        if self.day_high is None or bar.high > self.day_high:
            self.day_high = bar.high
        if self.day_low is None or bar.low < self.day_low:
            self.day_low = bar.low
        self.last_day_close = bar.close

        # ── Build opening range (9:30 - 9:44) ────────────────────────
        if bar_time < OR_END_TIME:
            if self.or_high is None or bar.high > self.or_high:
                self.or_high = bar.high
            if self.or_low is None or bar.low < self.or_low:
                self.or_low = bar.low
            return orders

        # Mark OR complete on the first bar at/after 9:45
        if not self.or_complete:
            self.or_complete = True

        # Need valid OR
        if self.or_high is None or self.or_low is None:
            return orders

        or_range = self.or_high - self.or_low

        # ── OR range filter (skip noise days and gap days) ────────────
        atr = self._atr()
        if or_range < atr * MIN_OR_ATR_RATIO or or_range > atr * MAX_OR_ATR_RATIO:
            return orders

        # ── Time filter ───────────────────────────────────────────────
        if bar_time < TRADE_START_TIME or bar_time >= TRADE_END_TIME:
            return orders

        # ── Skip if in position or max trades hit ─────────────────────
        if account.position.quantity != 0:
            return orders
        if self.trades_today >= MAX_TRADES_PER_DAY:
            return orders
        if account.day_pnl <= DAILY_LOSS_LIMIT:
            return orders

        # ── Position sizing: constant dollar risk ─────────────────────
        # Adaptive stops and targets on quiet days
        or_atr_ratio = or_range / atr if atr > 0 else 1.0
        is_quiet = or_atr_ratio < QUIET_DAY_THRESHOLD
        effective_stop = STOP_MULTIPLE_QUIET if is_quiet else STOP_MULTIPLE
        effective_target = TARGET_MULTIPLE_QUIET if is_quiet else TARGET_MULTIPLE
        stop_distance = or_range * effective_stop
        dollar_risk_per_contract = stop_distance * MES_POINT_VALUE
        if dollar_risk_per_contract <= 0:
            return orders

        qty = min(MAX_CONTRACTS, max(1, int(RISK_PER_TRADE / dollar_risk_per_contract)))

        # Anti-tilt: reduce to 1 contract after consecutive losses
        if self.consec_losses >= CONSEC_LOSS_THRESHOLD:
            qty = 1

        # ── Regime filter: skip counter-trend entries ────────────────
        recent_ret = self._recent_return()
        skip_long = recent_ret < -COUNTER_TREND_THRESHOLD   # no longs in bear
        skip_short = recent_ret > COUNTER_TREND_THRESHOLD    # no shorts in bull
        # Also skip longs in strong bull (OR breakout longs are "late" entries)
        if recent_ret > 0.05:
            skip_long = True

        # ── Long breakout ─────────────────────────────────────────────
        breakout_buffer = or_range * BREAKOUT_BUFFER
        if not skip_long and not self.traded_long and bar.close > self.or_high + breakout_buffer and bar.close > bar.vwap:
            self.trade_counter += 1
            self.traded_long = True
            self.trades_today += 1
            oco_id = f"orb_{self.trade_counter}"

            # Entry
            entry = Order(
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=qty,
                tag=f"orb_long_{self.trade_counter}",
            )

            # Stop: adaptive distance below OR high
            stop_price = round((self.or_high - or_range * effective_stop - 0.25) * 4) / 4
            # Target: adaptive multiple of OR range above OR high
            target_price = round((self.or_high + or_range * effective_target) * 4) / 4

            stop = Order(
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                quantity=qty,
                stop_price=stop_price,
                tag=f"orb_stop_{self.trade_counter}",
                oco_group=oco_id,
            )
            target = Order(
                side=OrderSide.SELL,
                order_type=OrderType.LIMIT,
                quantity=qty,
                limit_price=target_price,
                tag=f"orb_target_{self.trade_counter}",
                oco_group=oco_id,
            )
            orders.extend([entry, stop, target])

        # ── Short breakout ────────────────────────────────────────────
        elif not skip_short and not self.traded_short and bar.close < self.or_low - breakout_buffer and bar.close < bar.vwap:
            self.trade_counter += 1
            self.traded_short = True
            self.trades_today += 1
            oco_id = f"orb_{self.trade_counter}"

            # Entry
            entry = Order(
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=qty,
                tag=f"orb_short_{self.trade_counter}",
            )

            # Stop: adaptive distance above OR low
            stop_price = round((self.or_low + or_range * effective_stop + 0.25) * 4) / 4
            # Target: adaptive multiple of OR range below OR low
            target_price = round((self.or_low - or_range * effective_target) * 4) / 4

            stop = Order(
                side=OrderSide.BUY,
                order_type=OrderType.STOP,
                quantity=qty,
                stop_price=stop_price,
                tag=f"orb_stop_{self.trade_counter}",
                oco_group=oco_id,
            )
            target = Order(
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                quantity=qty,
                limit_price=target_price,
                tag=f"orb_target_{self.trade_counter}",
                oco_group=oco_id,
            )
            orders.extend([entry, stop, target])

        return orders

    def on_fill(self, fill) -> None:
        """Track consecutive losses for anti-tilt sizing."""
        tag = fill.tag

        # Entry fill — record price and side
        if tag.startswith("orb_long_") or tag.startswith("orb_short_"):
            self.last_entry_price = fill.fill_price
            self.last_entry_side = fill.side
            return

        # Exit fill — compute PnL for consec loss tracking
        if self.last_entry_price is not None:
            if self.last_entry_side and self.last_entry_side.value == "BUY":
                pnl = fill.fill_price - self.last_entry_price
            else:
                pnl = self.last_entry_price - fill.fill_price

            if pnl < 0:
                self.consec_losses += 1
            else:
                self.consec_losses = 0

            self.last_entry_price = None
            self.last_entry_side = None

    def on_day_start(self, date) -> None:
        pass

    def on_day_end(self, date) -> None:
        pass
