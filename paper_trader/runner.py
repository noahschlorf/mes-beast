"""Multi-strategy paper trader -- runs daily after market close."""

import os
import time as time_module
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from engine.types import Bar
from engine.simulator import run_backtest
from engine.metrics import compute_all_metrics
from strategies.registry import get_strategy, list_strategies, STRATEGY_MAP
from paper_trader.notifications import send_notification
from paper_trader.trade_log import log_trades, load_all_trades, already_processed
from paper_trader.stats import compute_running_stats, format_daily_report

ET = ZoneInfo("America/New_York")

# ── Data Download ─────────────────────────────────────────────────────────────


def download_today_data() -> pd.DataFrame:
    """Download recent ES=F data via yfinance (5 day, 2-minute bars).

    Returns:
        DataFrame with columns: Datetime, Open, High, Low, Close, Volume
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance is required: pip install yfinance")

    ticker = yf.Ticker("ES=F")
    df = ticker.history(period="5d", interval="2m")

    if df.empty:
        # Fallback to SPY if futures data unavailable
        ticker = yf.Ticker("SPY")
        df = ticker.history(period="5d", interval="2m")
        if not df.empty:
            # Scale to ES-level prices
            for col in ["Open", "High", "Low", "Close"]:
                df[col] = df[col] * 10.0

    df = df.reset_index()
    return df


def get_today_bars(df: pd.DataFrame, target_date=None) -> list[Bar]:
    """Extract bars for the most recent trading day (or target_date).

    Converts DataFrame rows into engine Bar objects for the backtester.

    Args:
        df: DataFrame from download_today_data()
        target_date: optional date to filter for. Defaults to most recent.

    Returns:
        list of Bar objects for RTH hours
    """
    if df.empty:
        return []

    # Ensure datetime column
    dt_col = None
    for col in ["Datetime", "Date", "datetime", "date"]:
        if col in df.columns:
            dt_col = col
            break
    if dt_col is None and df.index.name in ("Datetime", "Date"):
        df = df.reset_index()
        dt_col = df.columns[0]

    if dt_col is None:
        print("Cannot find datetime column in data")
        return []

    df[dt_col] = pd.to_datetime(df[dt_col])

    # Localize to ET if needed
    if df[dt_col].dt.tz is None:
        df[dt_col] = df[dt_col].dt.tz_localize(ET)
    else:
        df[dt_col] = df[dt_col].dt.tz_convert(ET)

    df["_date"] = df[dt_col].dt.date

    if target_date is not None:
        day_df = df[df["_date"] == target_date]
    else:
        # Most recent trading day
        latest_date = df["_date"].max()
        day_df = df[df["_date"] == latest_date]

    if day_df.empty:
        return []

    # Filter RTH: 9:30 - 16:00 ET
    rth_start = time(9, 30)
    rth_end = time(16, 0)
    day_df = day_df[
        (day_df[dt_col].dt.time >= rth_start) &
        (day_df[dt_col].dt.time < rth_end)
    ]

    bars = []
    for _, row in day_df.iterrows():
        ts = row[dt_col].to_pydatetime()
        bars.append(Bar(
            timestamp=ts,
            open=float(row.get("Open", row.get("open", 0))),
            high=float(row.get("High", row.get("high", 0))),
            low=float(row.get("Low", row.get("low", 0))),
            close=float(row.get("Close", row.get("close", 0))),
            volume=int(row.get("Volume", row.get("volume", 0))),
            vwap=float(row.get("Close", row.get("close", 0))),  # approximate
            bar_count=1,
        ))

    return bars


# ── Strategy Execution ────────────────────────────────────────────────────────


def run_all_strategies(bars: list[Bar], target_date,
                       strategy_ids: list[str] = None) -> list[dict]:
    """Run all (or selected) strategies on today's bars via the engine.

    Args:
        bars: list of Bar objects for today
        target_date: date for logging
        strategy_ids: optional list of strategy IDs to run. Default: all.

    Returns:
        list of trade dicts across all strategies
    """
    if strategy_ids is None:
        strategy_ids = sorted(STRATEGY_MAP.keys())

    all_paper_trades = []

    for sid in strategy_ids:
        if already_processed(target_date, sid):
            print(f"  {sid}: already processed for {target_date}, skipping")
            continue

        try:
            strategy = get_strategy(sid)
            print(f"  Running {sid} ({strategy.__class__.__name__})...")

            result = run_backtest(bars, strategy=strategy)

            # Convert engine trades to paper trade dicts
            paper_trades = []
            for trade in result.trades:
                t = {
                    'date': str(target_date),
                    'strategy': sid,
                    'time': trade.entry_time.strftime("%H:%M"),
                    'direction': trade.side.value if hasattr(trade.side, 'value') else str(trade.side),
                    'entry': f"{trade.entry_price:.2f}",
                    'stop': '',
                    'target': '',
                    'exit': f"{trade.exit_price:.2f}",
                    'outcome': 'WIN' if trade.net_pnl > 0 else 'LOSS',
                    'pnl_pts': f"{(trade.exit_price - trade.entry_price):.2f}",
                    'pnl_dol': f"{trade.net_pnl:.2f}",
                    'or_range': '',
                    'vwap_dist': '',
                }
                paper_trades.append(t)

            log_trades(paper_trades, target_date, sid)
            all_paper_trades.extend(paper_trades)

            n_trades = len(paper_trades)
            total_pnl = sum(trade.net_pnl for trade in result.trades)
            print(f"    {n_trades} trades, PnL: ${total_pnl:+,.2f}")

        except Exception as e:
            print(f"  {sid}: ERROR — {e}")

    return all_paper_trades


# ── Daily Job ─────────────────────────────────────────────────────────────────


def daily_job(strategy_ids: list[str] = None):
    """Main daily job — download data, run strategies, send report.

    Args:
        strategy_ids: optional list of strategy IDs. Default: all.
    """
    print(f"\n{'=' * 60}")
    print(f"  Paper Trader — {datetime.now(ET).strftime('%Y-%m-%d %H:%M ET')}")
    print(f"{'=' * 60}")

    # Download data
    print("\nDownloading market data...")
    try:
        df = download_today_data()
    except Exception as e:
        msg = f"Paper trader: failed to download data — {e}"
        print(msg)
        send_notification(msg)
        return

    if df.empty:
        msg = "Paper trader: no data returned from yfinance"
        print(msg)
        send_notification(msg)
        return

    # Get today's bars
    bars = get_today_bars(df)
    if not bars:
        msg = "Paper trader: no RTH bars found for today"
        print(msg)
        send_notification(msg)
        return

    target_date = bars[0].timestamp.date()
    print(f"  Date: {target_date}, Bars: {len(bars)}")

    # Run strategies
    if strategy_ids is None:
        strategy_ids = sorted(STRATEGY_MAP.keys())

    print(f"\nRunning {len(strategy_ids)} strategies...")
    all_trades = run_all_strategies(bars, target_date, strategy_ids)

    # Build and send report
    print("\nGenerating report...")

    # Reload all trades for the day (includes any previously logged)
    day_trades = [
        t for t in load_all_trades()
        if t.get('date') == str(target_date)
    ]

    report = format_daily_report(day_trades, strategy_ids, str(target_date))
    print(report)

    # Send notification
    sent = send_notification(report)
    tg = "sent" if sent.get("telegram") else "skipped"
    dc = "sent" if sent.get("discord") else "skipped"
    print(f"\nNotifications: Telegram={tg}, Discord={dc}")


# ── Scheduler ─────────────────────────────────────────────────────────────────


def run_scheduler(strategy_ids: list[str] = None, run_time: str = "16:30"):
    """Run the daily job on a schedule.

    Args:
        strategy_ids: optional list of strategy IDs
        run_time: time string in HH:MM format (ET). Default: 16:30
    """
    try:
        import schedule
    except ImportError:
        raise ImportError("schedule is required: pip install schedule")

    print(f"Scheduling daily job at {run_time} ET")
    print(f"Strategies: {strategy_ids or 'all'}")
    print("Press Ctrl+C to stop.\n")

    def job():
        daily_job(strategy_ids=strategy_ids)

    schedule.every().monday.at(run_time).do(job)
    schedule.every().tuesday.at(run_time).do(job)
    schedule.every().wednesday.at(run_time).do(job)
    schedule.every().thursday.at(run_time).do(job)
    schedule.every().friday.at(run_time).do(job)

    # Run immediately if within trading hours on a weekday
    now = datetime.now(ET)
    if now.weekday() < 5 and now.hour >= 16:
        print("Market closed — running now...")
        job()

    try:
        while True:
            schedule.run_pending()
            time_module.sleep(60)
    except KeyboardInterrupt:
        print("\nScheduler stopped.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MES paper trader")
    parser.add_argument("--strategies", default=None,
                        help="Comma-separated strategy IDs")
    parser.add_argument("--once", action="store_true",
                        help="Run once instead of scheduling")
    parser.add_argument("--time", default="16:30",
                        help="Schedule time in HH:MM ET (default: 16:30)")
    args = parser.parse_args()

    sids = [s.strip() for s in args.strategies.split(",")] if args.strategies else None

    if args.once:
        daily_job(strategy_ids=sids)
    else:
        run_scheduler(strategy_ids=sids, run_time=args.time)
