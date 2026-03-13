"""Market data polling loop for the live paper trader.

Fetches bars from Polygon.io (or yfinance fallback), feeds them to each
strategy in the registry, and updates account state.
"""

import logging
from datetime import datetime, time
from threading import Event
from typing import Optional
from zoneinfo import ZoneInfo

from engine.types import Bar, OrderSide, Fill, FillReason
from engine.cost_model import compute_slippage_ticks, apply_slippage, compute_commission
from live.strategy_registry import StrategyRegistry, StrategySlot

logger = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")

RTH_START = time(9, 30)
RTH_END = time(16, 0)
FORCE_CLOSE_TIME = time(15, 55)

POLL_INTERVAL_SECONDS = 60  # 1-minute bars


def _is_rth(now_et: datetime) -> bool:
    """Check if current time is within Regular Trading Hours."""
    t = now_et.time()
    return RTH_START <= t < RTH_END


def _fetch_latest_bar_yfinance() -> Optional[Bar]:
    """Fetch the most recent 1-min bar via yfinance (fallback)."""
    try:
        import yfinance as yf
        import pandas as pd

        ticker = yf.Ticker("ES=F")
        df = ticker.history(period="1d", interval="1m")

        if df.empty:
            ticker = yf.Ticker("SPY")
            df = ticker.history(period="1d", interval="1m")
            if not df.empty:
                for col in ["Open", "High", "Low", "Close"]:
                    df[col] = df[col] * 10.0

        if df.empty:
            return None

        df = df.reset_index()
        dt_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
        df[dt_col] = pd.to_datetime(df[dt_col])

        if df[dt_col].dt.tz is None:
            df[dt_col] = df[dt_col].dt.tz_localize(ET)
        else:
            df[dt_col] = df[dt_col].dt.tz_convert(ET)

        row = df.iloc[-1]
        ts = row[dt_col].to_pydatetime()

        return Bar(
            timestamp=ts,
            open=float(row.get("Open", row.get("open", 0))),
            high=float(row.get("High", row.get("high", 0))),
            low=float(row.get("Low", row.get("low", 0))),
            close=float(row.get("Close", row.get("close", 0))),
            volume=int(row.get("Volume", row.get("volume", 0))),
            vwap=float(row.get("Close", row.get("close", 0))),
            bar_count=1,
        )
    except Exception as e:
        logger.error("Failed to fetch bar via yfinance: %s", e)
        return None


def _process_bar(slot: StrategySlot, bar: Bar) -> None:
    """Feed a single bar to a strategy slot and process orders."""
    sm = slot.state_manager
    strategy = slot.strategy

    # Get orders from strategy
    try:
        new_orders = strategy.on_bar(bar, sm.account)
    except Exception as e:
        logger.error("Strategy %s error on bar: %s", slot.id, e)
        new_orders = []

    if new_orders is None:
        new_orders = []

    # Process market orders immediately (simplified for live trading)
    for order in new_orders:
        try:
            fill = _simulate_fill(order, bar)
            if fill:
                sm.apply_fill(fill)
                if hasattr(strategy, "on_fill"):
                    strategy.on_fill(fill)
        except Exception as e:
            logger.error("Fill error for %s: %s", slot.id, e)

    # Mark-to-market
    sm.update_unrealized(bar.close)
    sm.last_bar_time = bar.timestamp.isoformat()
    sm.status = "trading"


def _simulate_fill(order, bar: Bar) -> Optional[Fill]:
    """Create a simulated fill for a market order against the current bar."""
    qty = order.quantity
    slippage_ticks = compute_slippage_ticks(bar, qty)
    fill_price = apply_slippage(bar.close, order.side, slippage_ticks)
    commission = compute_commission(qty)

    return Fill(
        timestamp=bar.timestamp,
        side=order.side,
        quantity=qty,
        fill_price=fill_price,
        commission=commission,
        slippage=abs(fill_price - bar.close) * 5.0 * qty,
        reason=FillReason.MARKET,
        tag=order.tag if hasattr(order, "tag") else "",
    )


def _force_close_all(registry: StrategyRegistry, bar: Bar) -> None:
    """Force-close all open positions at end of day."""
    for slot in registry.all_slots():
        sm = slot.state_manager
        pos = sm.account.position
        if pos.quantity != 0:
            close_side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            qty = abs(pos.quantity)
            slippage_ticks = compute_slippage_ticks(bar, qty)
            fill_price = apply_slippage(bar.close, close_side, slippage_ticks)
            commission = compute_commission(qty)

            fill = Fill(
                timestamp=bar.timestamp,
                side=close_side,
                quantity=qty,
                fill_price=fill_price,
                commission=commission,
                slippage=abs(fill_price - bar.close) * 5.0 * qty,
                reason=FillReason.FORCE_CLOSE,
                tag="force_close",
            )
            sm.apply_fill(fill)
            if hasattr(slot.strategy, "on_fill"):
                slot.strategy.on_fill(fill)
            logger.info("Force-closed position for %s", slot.id)


def _daily_prep(registry: StrategyRegistry, today) -> None:
    """Reset daily state and notify strategies of new day."""
    for slot in registry.all_slots():
        slot.state_manager.reset_daily()
        if hasattr(slot.strategy, "on_day_start"):
            slot.strategy.on_day_start(today)
        slot.state_manager.status = "waiting"


def _end_of_day(registry: StrategyRegistry, today) -> None:
    """End-of-day processing for all strategies."""
    for slot in registry.all_slots():
        if hasattr(slot.strategy, "on_day_end"):
            slot.strategy.on_day_end(today)
        slot.state_manager.status = "idle"
        slot.state_manager.save()


def polling_loop(registry: StrategyRegistry, stop_event: Event) -> None:
    """Main polling loop — runs in a background thread.

    Fetches bars once per poll interval, then feeds to all strategies.
    Handles daily prep, force close, and end-of-day automatically.
    """
    current_date = None
    last_bar_ts = None

    logger.info("Polling loop started with %d strategies", len(registry))

    while not stop_event.is_set():
        now_et = datetime.now(ET)
        today = now_et.date()

        # New day handling
        if current_date is None or today != current_date:
            if current_date is not None:
                _end_of_day(registry, current_date)
            current_date = today
            _daily_prep(registry, today)

        # Only poll during RTH
        if not _is_rth(now_et):
            for slot in registry.all_slots():
                slot.state_manager.status = "closed"
            stop_event.wait(30)
            continue

        # Fetch latest bar
        bar = _fetch_latest_bar_yfinance()

        if bar is None:
            logger.debug("No bar received, waiting...")
            stop_event.wait(POLL_INTERVAL_SECONDS)
            continue

        # Skip duplicate bars
        bar_ts = bar.timestamp.isoformat()
        if bar_ts == last_bar_ts:
            stop_event.wait(POLL_INTERVAL_SECONDS)
            continue
        last_bar_ts = bar_ts

        # Force close at 15:55 ET
        if now_et.time() >= FORCE_CLOSE_TIME:
            _force_close_all(registry, bar)
            _end_of_day(registry, today)
            stop_event.wait(POLL_INTERVAL_SECONDS)
            continue

        # Feed bar to all strategies
        for slot in registry.all_slots():
            _process_bar(slot, bar)

        # Periodic state save (every bar)
        for slot in registry.all_slots():
            slot.state_manager.save()

        stop_event.wait(POLL_INTERVAL_SECONDS)

    # Clean shutdown
    if current_date is not None:
        _end_of_day(registry, current_date)
    logger.info("Polling loop stopped")
