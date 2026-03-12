"""
Strategy 1: Enhanced Opening Range Pullback (STR-001 / US-010)

Improvements over strategy_optimizer.py OR pullback:
- ATR-scaled stops instead of fixed point stops
- Volume confirmation on breakout bar (above 1.5x 20-bar average)
- OR range quality filter (skip degenerate ranges < 3pts or > 30pts)
- Noise boundary concept from Zarattini et al. 2024

Source papers: P003 (Zarattini et al. 2024), P004 (Maroy 2025)
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import time as dtime

from strategies.base_strategy import BaseStrategy
from data.preparer import compute_vwap, compute_atr
from data.cost_model import calculate_friction
import config


def _to_eastern(df: pd.DataFrame) -> pd.DataFrame:
    """Convert DataFrame index to US/Eastern timezone."""
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("US/Eastern")
    return df


def _compute_rth_opening_range(df: pd.DataFrame, or_minutes: int = 15) -> pd.DataFrame:
    """Compute opening range from RTH open (9:30 ET).

    df must already be in US/Eastern timezone.
    """
    rth_open = dtime(9, 30)
    or_high = pd.Series(np.nan, index=df.index, dtype=float)
    or_low = pd.Series(np.nan, index=df.index, dtype=float)
    or_complete = pd.Series(False, index=df.index, dtype=bool)

    dates = df.index.date
    unique_dates = pd.Series(dates).unique()

    for day in unique_dates:
        day_mask = dates == day
        day_df = df.loc[day_mask]

        if day_df.empty:
            continue

        # Find the RTH open bar (9:30 ET)
        rth_bars = day_df[day_df.index.time >= rth_open]
        if rth_bars.empty:
            continue

        rth_start = rth_bars.index[0]
        or_end_time = rth_start + pd.Timedelta(minutes=or_minutes)

        # Bars within the OR window
        or_bars = day_df.loc[(day_df.index >= rth_start) & (day_df.index < or_end_time)]
        if or_bars.empty:
            continue

        # Running high/low during OR window (causal)
        running_high = or_bars["High"].expanding().max()
        running_low = or_bars["Low"].expanding().min()
        or_high.loc[or_bars.index] = running_high
        or_low.loc[or_bars.index] = running_low

        # Final OR high/low for bars after the OR window
        final_or_high = or_bars["High"].max()
        final_or_low = or_bars["Low"].min()

        post_or_mask = (day_df.index >= or_end_time) & (day_df.index.time >= rth_open)
        post_or_idx = day_df.loc[post_or_mask].index
        or_high.loc[post_or_idx] = final_or_high
        or_low.loc[post_or_idx] = final_or_low
        or_complete.loc[post_or_idx] = True

    result = df.copy()
    result["or_high"] = or_high
    result["or_low"] = or_low
    result["or_complete"] = or_complete
    return result


class ORPullbackEnhanced(BaseStrategy):
    """Enhanced Opening Range Pullback strategy with ATR-scaled stops,
    volume confirmation, and OR range quality filtering."""

    def __init__(
        self,
        or_minutes: int = 15,
        noise_boundary_k: float = 0.5,
        volume_confirmation: float = 1.5,
        atr_stop_multiplier: float = 1.5,
        atr_target_multiplier: float = 2.5,
        min_or_range: float = 3.0,
        max_or_range: float = 30.0,
        atr_period: int = 14,
        volume_lookback: int = 20,
        contracts: int = config.CONTRACTS,
        max_trades_per_day: int = 2,
    ):
        self.or_minutes = or_minutes
        self.noise_boundary_k = noise_boundary_k
        self.volume_confirmation = volume_confirmation
        self.atr_stop_multiplier = atr_stop_multiplier
        self.atr_target_multiplier = atr_target_multiplier
        self.min_or_range = min_or_range
        self.max_or_range = max_or_range
        self.atr_period = atr_period
        self.volume_lookback = volume_lookback
        self.contracts = contracts
        self.max_trades_per_day = max_trades_per_day
        # ET times
        self.entry_start = dtime(9, 45)
        self.entry_end = dtime(14, 0)
        self.session_close = dtime(15, 45)
        self.rth_open = dtime(9, 30)
        self.rth_close = dtime(16, 0)
        self._metrics = {}

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data with indicators. Convert to Eastern, filter RTH, add indicators."""
        df = _to_eastern(df)

        # Compute ATR on all data first (for a robust estimate)
        df["atr"] = compute_atr(df, period=self.atr_period)

        # Filter to RTH only (9:30-16:00 ET) for signal generation
        rth_mask = (df.index.time >= self.rth_open) & (df.index.time <= self.rth_close)
        rth_df = df.loc[rth_mask].copy()

        # Compute VWAP on RTH data only (resets daily from RTH open)
        rth_df["vwap"] = compute_vwap(rth_df)

        # Compute opening range from RTH open
        rth_df = _compute_rth_opening_range(rth_df, or_minutes=self.or_minutes)

        # Rolling volume average (causal)
        rth_df["vol_avg"] = rth_df["Volume"].rolling(
            window=self.volume_lookback, min_periods=5
        ).mean()

        return rth_df

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate enhanced OR pullback signals.

        Signal is generated on the bar AFTER the breakout bar (next bar open entry).
        All data used is causal -- only past/current bar data at signal time.

        Returns DataFrame with columns:
            date, time, direction, entry_price, stop_price, target_price,
            signal_strength, signal_time, reference_time
        """
        rth_df = self._prepare_data(df)

        signals = []
        dates = rth_df.index.date
        unique_dates = pd.Series(dates).unique()

        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]

            if len(day_df) < 5:
                continue

            trades_today = 0
            broken_up = False
            broken_down = False

            for i in range(1, len(day_df)):
                bar = day_df.iloc[i]
                prev_bar = day_df.iloc[i - 1]
                bar_time = day_df.index[i].time()

                # Skip if OR not complete
                if not bar["or_complete"]:
                    continue

                # Skip outside entry window
                if bar_time < self.entry_start or bar_time > self.entry_end:
                    continue

                # Skip if max trades reached
                if trades_today >= self.max_trades_per_day:
                    break

                # Skip if ATR or VWAP not available
                if pd.isna(bar["atr"]) or pd.isna(bar["vwap"]) or bar["atr"] <= 0:
                    continue

                or_high = bar["or_high"]
                or_low = bar["or_low"]

                if pd.isna(or_high) or pd.isna(or_low):
                    continue

                or_range = or_high - or_low

                # OR range quality filter
                if or_range < self.min_or_range or or_range > self.max_or_range:
                    continue

                atr = bar["atr"]

                # Noise boundaries (ATR-scaled)
                upper_boundary = or_high + self.noise_boundary_k * atr
                lower_boundary = or_low - self.noise_boundary_k * atr

                # Check for breakout on PREVIOUS bar
                prev_close = prev_bar["Close"]
                prev_high = prev_bar["High"]
                prev_low = prev_bar["Low"]
                prev_vol = prev_bar["Volume"]
                prev_vol_avg = prev_bar["vol_avg"]

                # Volume confirmation on the breakout bar
                if pd.isna(prev_vol_avg) or prev_vol_avg <= 0:
                    continue
                vol_ratio = prev_vol / prev_vol_avg

                # --- LONG signal: prev bar broke above upper noise boundary ---
                if (
                    not broken_up
                    and prev_close > upper_boundary
                    and prev_high > upper_boundary
                    and vol_ratio >= self.volume_confirmation
                ):
                    broken_up = True

                    # ATR-scaled stop/target distances (engine sets absolute prices)
                    stop_distance = self.atr_stop_multiplier * atr
                    target_distance = self.atr_target_multiplier * atr

                    # Signal strength: volume ratio * OR quality
                    signal_strength = min(vol_ratio / self.volume_confirmation, 2.0) * \
                        min(or_range / 10.0, 1.5)

                    signals.append({
                        "date": day_df.index[i].strftime("%Y-%m-%d"),
                        "time": day_df.index[i].strftime("%H:%M"),
                        "direction": "long",
                        "stop_distance": round(stop_distance, 2),
                        "target_distance": round(target_distance, 2),
                        "signal_strength": round(signal_strength, 3),
                        "signal_time": day_df.index[i],
                        "or_high": or_high,
                        "or_low": or_low,
                        "or_range": round(or_range, 2),
                        "atr": round(atr, 2),
                        "vol_ratio": round(vol_ratio, 2),
                    })
                    trades_today += 1

                # --- SHORT signal: prev bar broke below lower noise boundary ---
                if (
                    not broken_down
                    and prev_close < lower_boundary
                    and prev_low < lower_boundary
                    and vol_ratio >= self.volume_confirmation
                ):
                    broken_down = True

                    stop_distance = self.atr_stop_multiplier * atr
                    target_distance = self.atr_target_multiplier * atr

                    signal_strength = min(vol_ratio / self.volume_confirmation, 2.0) * \
                        min(or_range / 10.0, 1.5)

                    signals.append({
                        "date": day_df.index[i].strftime("%Y-%m-%d"),
                        "time": day_df.index[i].strftime("%H:%M"),
                        "direction": "short",
                        "stop_distance": round(stop_distance, 2),
                        "target_distance": round(target_distance, 2),
                        "signal_strength": round(signal_strength, 3),
                        "signal_time": day_df.index[i],
                        "or_high": or_high,
                        "or_low": or_low,
                        "or_range": round(or_range, 2),
                        "atr": round(atr, 2),
                        "vol_ratio": round(vol_ratio, 2),
                    })
                    trades_today += 1

        signals_df = pd.DataFrame(signals)
        return signals_df

    def backtest(self, df: pd.DataFrame) -> dict:
        """Run backtest using shared engine (next-bar entry, daily Sharpe)."""
        from strategies.backtest_engine import simulate_trades, compute_metrics

        signals_df = self.generate_signals(df)
        if signals_df.empty:
            self._metrics = {
                "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
                "sharpe": 0.0, "max_drawdown": 0.0, "ev_per_trade": 0.0,
                "total_pnl": 0.0, "trade_log": [],
            }
            return self._metrics

        price_df = self._prepare_data(df)
        trade_log = simulate_trades(
            signals_df, price_df,
            contracts=self.contracts,
            session_close=self.session_close,
        )
        metrics = compute_metrics(trade_log, price_df)
        metrics["trade_log"] = trade_log
        self._metrics = metrics
        return self._metrics

    def get_metrics(self) -> dict:
        """Return current strategy metrics (without trade_log for summary)."""
        summary = {k: v for k, v in self._metrics.items() if k != "trade_log"}
        return summary


def run_and_save():
    """Fetch ES=F 5-min 60d data, run backtest, and save results."""
    from data.fetcher import fetch_es_data

    print("Fetching ES=F 5-min 60d data...")
    df = fetch_es_data(interval="5m", period="60d")
    print(f"  Got {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    strategy = ORPullbackEnhanced()
    print("Running backtest...")
    results = strategy.backtest(df)

    print(f"\n=== Enhanced OR Pullback Results ===")
    print(f"  Trades:        {results['trades']}")
    print(f"  Win Rate:      {results['win_rate']:.1%}")
    print(f"  Profit Factor: {results['profit_factor']:.2f}")
    print(f"  Sharpe:        {results['sharpe']:.2f}")
    print(f"  Max Drawdown:  ${results['max_drawdown']:.2f}")
    print(f"  EV/Trade:      ${results['ev_per_trade']:.2f}")
    print(f"  Total PnL:     ${results['total_pnl']:.2f}")

    if results['trade_log']:
        from collections import Counter
        reasons = Counter(t['exit_reason'] for t in results['trade_log'])
        print(f"  Exit Reasons:  {dict(reasons)}")

    # Save results
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "strategies", "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "or_pullback_enhanced_results.json")

    save_results = results.copy()
    save_results["strategy"] = "ORPullbackEnhanced"
    save_results["parameters"] = {
        "or_minutes": strategy.or_minutes,
        "noise_boundary_k": strategy.noise_boundary_k,
        "volume_confirmation": strategy.volume_confirmation,
        "atr_stop_multiplier": strategy.atr_stop_multiplier,
        "atr_target_multiplier": strategy.atr_target_multiplier,
        "min_or_range": strategy.min_or_range,
        "max_or_range": strategy.max_or_range,
        "atr_period": strategy.atr_period,
        "contracts": strategy.contracts,
    }
    save_results["data_range"] = {
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "bars": len(df),
    }

    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)

    print(f"\nResults saved to {results_path}")
    return results


if __name__ == "__main__":
    run_and_save()
