"""
Shared backtest engine for all MES/ES strategies.

Fixes from original per-strategy implementations:
1. Sharpe: daily PnL (including zero-trade days), not per-trade
2. Entry: NEXT bar's Open after signal (eliminates lookahead bias)
3. Overlap: only one position at a time
4. Stops: 1-tick adverse slippage on stop fills
"""

import pandas as pd
import numpy as np
from datetime import time as dtime

from data.cost_model import calculate_friction
import config


def simulate_trades(
    signals_df: pd.DataFrame,
    price_df: pd.DataFrame,
    contracts: int = config.CONTRACTS,
    session_close: dtime = dtime(15, 55),
) -> list:
    """Simulate trades from signal DataFrame.

    Entry at the first bar AFTER signal_time (next-bar entry).
    Only one trade open at a time. Stop fills include 1-tick slippage.

    Required signals_df columns:
        signal_time  : datetime — when signal was generated
        direction    : str — "long" or "short"
        stop_distance  : float — distance from entry to stop (positive)
        target_distance: float — distance from entry to target (positive)

    Any other columns are carried through to the trade_log.

    Args:
        signals_df: Signal DataFrame.
        price_df: RTH OHLCV DataFrame with DatetimeIndex.
        contracts: Position size.
        session_close: Time to force-exit open positions.

    Returns:
        List of trade dicts.
    """
    if signals_df.empty:
        return []

    friction = calculate_friction(
        contracts=contracts,
        slippage_ticks=config.SLIPPAGE_TICKS,
        commission_per_side=config.COMMISSION_PER_SIDE,
    )

    # Sort signals chronologically
    sdf = signals_df.sort_values("signal_time").reset_index(drop=True)

    trade_log = []
    # Sentinel: before any real data
    _tz = price_df.index.tz
    in_trade_until = pd.Timestamp("1970-01-01", tz="UTC")
    if _tz is not None:
        in_trade_until = in_trade_until.tz_convert(_tz)

    for _, signal in sdf.iterrows():
        signal_time = pd.Timestamp(signal["signal_time"])
        if signal_time.tzinfo is None and _tz is not None:
            signal_time = signal_time.tz_localize(_tz)
        elif signal_time.tzinfo is not None and _tz is not None:
            signal_time = signal_time.tz_convert(_tz)

        # Overlap protection: skip if previous trade hasn't exited
        if signal_time <= in_trade_until:
            continue

        direction = signal["direction"]
        stop_dist = float(signal["stop_distance"])
        target_dist = float(signal["target_distance"])

        # NEXT-BAR ENTRY: first bar strictly after signal_time
        future_mask = price_df.index > signal_time
        if not future_mask.any():
            continue

        entry_idx = price_df.index[future_mask][0]
        entry_price = float(price_df.loc[entry_idx, "Open"])

        # Absolute stop/target anchored to actual entry price
        if direction == "long":
            stop_price = entry_price - stop_dist
            target_price = entry_price + target_dist
        else:
            stop_price = entry_price + stop_dist
            target_price = entry_price - target_dist

        # Simulate from bars AFTER entry bar
        sim_mask = price_df.index > entry_idx
        sim_bars = price_df.loc[sim_mask]

        exit_price = None
        exit_time = None
        exit_reason = None

        for bar_idx, bar in sim_bars.iterrows():
            bar_time = bar_idx.time()

            # Session close exit
            if bar_time >= session_close:
                exit_price = float(bar["Close"])
                exit_time = bar_idx
                exit_reason = "session_close"
                break

            # Check stop BEFORE target (conservative)
            if direction == "long":
                if bar["Low"] <= stop_price:
                    exit_price = stop_price - config.TICK_SIZE
                    exit_time = bar_idx
                    exit_reason = "stop_loss"
                    break
                if bar["High"] >= target_price:
                    exit_price = target_price
                    exit_time = bar_idx
                    exit_reason = "target"
                    break
            else:
                if bar["High"] >= stop_price:
                    exit_price = stop_price + config.TICK_SIZE
                    exit_time = bar_idx
                    exit_reason = "stop_loss"
                    break
                if bar["Low"] <= target_price:
                    exit_price = target_price
                    exit_time = bar_idx
                    exit_reason = "target"
                    break

        # End-of-data fallback
        if exit_price is None:
            if sim_bars.empty:
                exit_price = float(price_df.loc[entry_idx, "Close"])
                exit_time = entry_idx
            else:
                exit_price = float(sim_bars.iloc[-1]["Close"])
                exit_time = sim_bars.index[-1]
            exit_reason = "end_of_data"

        in_trade_until = exit_time

        # PnL
        if direction == "long":
            gross_pnl = (exit_price - entry_price) * config.POINT_VALUE * contracts
        else:
            gross_pnl = (entry_price - exit_price) * config.POINT_VALUE * contracts
        net_pnl = gross_pnl - friction

        trade = {
            "date": entry_idx.strftime("%Y-%m-%d"),
            "entry_time": str(entry_idx),
            "exit_time": str(exit_time),
            "direction": direction,
            "entry_price": round(entry_price, 2),
            "exit_price": round(exit_price, 2),
            "stop_price": round(stop_price, 2),
            "target_price": round(target_price, 2),
            "gross_pnl": round(gross_pnl, 2),
            "friction": round(friction, 2),
            "net_pnl": round(net_pnl, 2),
            "exit_reason": exit_reason,
        }

        # Carry through extra signal columns as metadata
        skip = {
            "signal_time", "direction", "stop_distance", "target_distance",
            "entry_price", "stop_price", "target_price", "date", "time",
        }
        for col in signal.index:
            if col not in skip:
                val = signal[col]
                if isinstance(val, dict):
                    trade[col] = val
                elif isinstance(val, (np.floating, float)):
                    trade[col] = round(float(val), 4)
                elif isinstance(val, (np.integer, int)):
                    trade[col] = int(val)
                elif isinstance(val, (bool, np.bool_)):
                    trade[col] = bool(val)
                else:
                    trade[col] = val

        trade_log.append(trade)

    return trade_log


def compute_metrics(trade_log: list, price_df: pd.DataFrame) -> dict:
    """Compute strategy metrics with correct daily Sharpe.

    Sharpe uses daily PnL aggregated across all calendar trading days
    (including zero-trade days) rather than per-trade PnL.

    Args:
        trade_log: From simulate_trades().
        price_df: Full RTH price DataFrame for determining trading days.

    Returns:
        Metrics dict.
    """
    empty = {
        "trades": 0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "ev_per_trade": 0.0,
        "total_pnl": 0.0,
    }
    if not trade_log:
        return empty

    pnls = np.array([t["net_pnl"] for t in trade_log])
    trades = len(pnls)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    win_rate = len(wins) / trades
    total_pnl = float(pnls.sum())
    ev_per_trade = float(pnls.mean())

    gross_wins = float(wins.sum()) if len(wins) > 0 else 0.0
    gross_losses = float(abs(losses.sum())) if len(losses) > 0 else 0.001
    profit_factor = gross_wins / gross_losses

    # --- Correct daily Sharpe ---
    all_dates = sorted(set(price_df.index.date))
    daily_pnl = {d: 0.0 for d in all_dates}
    for t in trade_log:
        d = pd.Timestamp(t["entry_time"]).date()
        if d in daily_pnl:
            daily_pnl[d] += t["net_pnl"]

    daily_arr = np.array(list(daily_pnl.values()))
    if len(daily_arr) > 1 and daily_arr.std() > 0:
        sharpe = float((daily_arr.mean() / daily_arr.std()) * np.sqrt(252))
    else:
        sharpe = 0.0

    # Max drawdown (trade-sequential)
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    max_dd = float((peak - cum).max()) if len(cum) > 0 else 0.0

    return {
        "trades": trades,
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 2),
        "ev_per_trade": round(ev_per_trade, 2),
        "total_pnl": round(total_pnl, 2),
    }
