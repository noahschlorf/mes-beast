"""
Strategy 4: Intraday Momentum Breakout (Research-Driven) (STR-004 / US-013)

Entry logic based on US-002 research: the first 30-min directional move
predicts continuation. Enter on first pullback in direction of initial move
(not just breakout of range).

Distinct from OR pullback (STR-001):
- Uses 30-min range (not 15-min)
- Requires directional momentum score (close-to-close of first 6 bars)
- Enters on pullback, not breakout
- Entry window 10:00-11:00 ET only

Source papers: P001 (Gao et al. 2018, JFE), P003 (Zarattini et al. 2024)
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


class MomentumBreakout(BaseStrategy):
    """Intraday Momentum Breakout strategy based on first-30-min
    directional momentum with pullback entry.

    The hypothesis: the first 30 minutes establish directional momentum.
    Rather than buying the breakout, wait for the first pullback in the
    direction of the initial move — better R:R while capturing
    documented continuation (Gao et al. 2018).

    DISTINCT from OR pullback (STR-001):
    - 30-min range (not 15-min)
    - Momentum score = close-to-close of first 6 bars / ATR
    - Pullback entry, not breakout entry
    - Narrow entry window: 10:00-11:00 ET only
    """

    def __init__(
        self,
        momentum_period_bars: int = 6,
        min_momentum_score: float = 1.0,
        pullback_pct_min: float = 0.30,
        pullback_pct_max: float = 0.60,
        atr_stop_multiplier: float = 1.5,
        target_rr: float = 2.0,
        atr_period: int = 14,
        volume_confirmation: float = 1.2,
        volume_lookback_days: int = 20,
        contracts: int = config.CONTRACTS,
        max_trades_per_day: int = 2,
    ):
        self.momentum_period_bars = momentum_period_bars
        self.min_momentum_score = min_momentum_score
        self.pullback_pct_min = pullback_pct_min
        self.pullback_pct_max = pullback_pct_max
        self.atr_stop_multiplier = atr_stop_multiplier
        self.target_rr = target_rr
        self.atr_period = atr_period
        self.volume_confirmation = volume_confirmation
        self.volume_lookback_days = volume_lookback_days
        self.contracts = contracts
        self.max_trades_per_day = max_trades_per_day

        # ET time boundaries
        self.rth_open = dtime(9, 30)
        self.rth_close = dtime(16, 0)
        # 30-min momentum window ends at 10:00 ET
        self.momentum_window_end = dtime(10, 0)
        # Entry window: 10:00-11:00 ET only
        self.entry_start = dtime(10, 0)
        self.entry_end = dtime(11, 0)
        # Time stop for exits
        self.time_stop = dtime(13, 0)  # Exit before midday low-info window
        self.session_close = dtime(15, 45)  # Force close all

        self._metrics = {}

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data: convert to Eastern, filter RTH, add indicators."""
        df = _to_eastern(df)

        # Compute ATR on all data first for robust estimate
        df["atr"] = compute_atr(df, period=self.atr_period)

        # Filter to RTH only (9:30-16:00 ET)
        rth_mask = (df.index.time >= self.rth_open) & (df.index.time <= self.rth_close)
        rth_df = df.loc[rth_mask].copy()

        # Compute VWAP on RTH data (resets daily from RTH open)
        rth_df["vwap"] = compute_vwap(rth_df)

        return rth_df

    def _compute_first_30min_stats(self, day_df: pd.DataFrame) -> dict:
        """Compute first-30-min directional momentum and volume stats.

        Uses the first momentum_period_bars bars (default 6 = 30 min on 5-min data)
        from RTH open (9:30 ET).

        Returns dict with:
            - momentum_score: (last_close - first_close) / ATR
            - direction: 'long' or 'short' based on momentum
            - range_high: high of the 30-min window
            - range_low: low of the 30-min window
            - total_volume: sum of volume in 30-min window
            - valid: whether we have enough data
        """
        result = {"valid": False}

        # Filter to bars starting from RTH open
        rth_bars = day_df[day_df.index.time >= self.rth_open]
        if len(rth_bars) < self.momentum_period_bars:
            return result

        # First N bars (30-min window on 5-min data)
        first_bars = rth_bars.iloc[:self.momentum_period_bars]

        first_close = first_bars.iloc[0]["Close"]
        last_close = first_bars.iloc[-1]["Close"]
        range_high = first_bars["High"].max()
        range_low = first_bars["Low"].min()
        total_volume = first_bars["Volume"].sum()

        # ATR at the end of the momentum window
        atr = first_bars.iloc[-1]["atr"]
        if pd.isna(atr) or atr <= 0:
            return result

        # Directional momentum score: close-to-close of first 6 bars / ATR
        momentum = last_close - first_close
        momentum_score = momentum / atr

        result = {
            "valid": True,
            "momentum_score": momentum_score,
            "abs_momentum_score": abs(momentum_score),
            "direction": "long" if momentum_score > 0 else "short",
            "range_high": range_high,
            "range_low": range_low,
            "range_size": range_high - range_low,
            "total_volume": total_volume,
            "first_close": first_close,
            "last_close": last_close,
            "atr": atr,
            "momentum_end_time": first_bars.index[-1],
        }
        return result

    def _compute_rolling_30min_volume_avg(self, rth_df: pd.DataFrame) -> dict:
        """Compute rolling 20-day average of first-30-min total volume.

        Returns dict mapping date -> average first-30-min volume from prior days.
        Only uses historical data (causal).
        """
        dates = rth_df.index.date
        unique_dates = pd.Series(dates).unique()

        # Compute first-30-min volume per day
        daily_30min_volume = {}
        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]
            rth_bars = day_df[day_df.index.time >= self.rth_open]
            if len(rth_bars) >= self.momentum_period_bars:
                first_bars = rth_bars.iloc[:self.momentum_period_bars]
                daily_30min_volume[day] = first_bars["Volume"].sum()

        # Build rolling average from prior days only (causal)
        rolling_avg = {}
        sorted_dates = sorted(daily_30min_volume.keys())
        for i, day in enumerate(sorted_dates):
            # Use up to volume_lookback_days prior days
            lookback_start = max(0, i - self.volume_lookback_days)
            prior_days = sorted_dates[lookback_start:i]
            if len(prior_days) >= 3:  # Need at least 3 days for stable average
                prior_volumes = [daily_30min_volume[d] for d in prior_days]
                rolling_avg[day] = np.mean(prior_volumes)

        return rolling_avg

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate momentum breakout signals with pullback entry.

        Logic:
        1. Compute first-30-min directional momentum (close-to-close of bars 1-6)
        2. Require momentum score > min_momentum_score
        3. Require volume in first 30 min > 1.2x rolling 20-day avg
        4. After momentum window, wait for pullback of 30-60% of 30-min range
        5. Enter on first bar that resumes direction after pullback
        6. Entry window: 10:00-11:00 ET only

        All data used is causal.
        """
        rth_df = self._prepare_data(df)

        # Pre-compute rolling 30-min volume averages
        vol_avg_by_day = self._compute_rolling_30min_volume_avg(rth_df)

        signals = []
        dates = rth_df.index.date
        unique_dates = pd.Series(dates).unique()

        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]

            if len(day_df) < self.momentum_period_bars + 5:
                continue

            # Step 1: Compute first-30-min momentum
            stats = self._compute_first_30min_stats(day_df)
            if not stats["valid"]:
                continue

            # Step 2: Check momentum score threshold
            if stats["abs_momentum_score"] < self.min_momentum_score:
                continue

            # Step 3: Check volume confirmation
            if day in vol_avg_by_day:
                vol_avg = vol_avg_by_day[day]
                vol_ratio = stats["total_volume"] / vol_avg
                if vol_ratio < self.volume_confirmation:
                    continue
            else:
                # Not enough history for volume average — skip early days
                continue

            # Step 4-6: Look for pullback and entry within 10:00-11:00 ET
            direction = stats["direction"]
            range_high = stats["range_high"]
            range_low = stats["range_low"]
            range_size = stats["range_size"]
            atr = stats["atr"]

            if range_size <= 0:
                continue

            # Track pullback state
            pullback_detected = False
            pullback_extreme = None  # Lowest low (long) or highest high (short) during pullback
            trades_today = 0

            # Iterate over bars after the 30-min window
            post_momentum_bars = day_df[day_df.index.time >= self.momentum_window_end]

            for i in range(1, len(post_momentum_bars)):
                if trades_today >= self.max_trades_per_day:
                    break

                bar = post_momentum_bars.iloc[i]
                prev_bar = post_momentum_bars.iloc[i - 1]
                bar_time = post_momentum_bars.index[i].time()

                # Only consider entries within the entry window
                if bar_time > self.entry_end:
                    break  # Past entry window for this day

                bar_atr = bar["atr"]
                if pd.isna(bar_atr) or bar_atr <= 0:
                    continue

                if direction == "long":
                    # For long momentum: look for pullback (decline from range_high)
                    # Pullback = price drops into 30-60% of the 30-min range
                    pullback_depth = (range_high - prev_bar["Low"]) / range_size

                    if (pullback_depth >= self.pullback_pct_min and
                            pullback_depth <= self.pullback_pct_max):
                        pullback_detected = True
                        if pullback_extreme is None or prev_bar["Low"] < pullback_extreme:
                            pullback_extreme = prev_bar["Low"]

                    # Entry: after pullback, bar resumes direction (higher high than prev bar)
                    if pullback_detected and bar["High"] > prev_bar["High"]:
                        # Skip if outside entry window
                        if bar_time < self.entry_start:
                            continue

                        # Skip doji entry bars (anti-leakage)
                        if bar["Open"] == bar["Close"]:
                            continue

                        # Stop: use ATR-based distance (engine anchors to actual entry)
                        # Use pullback depth as minimum reference via ATR
                        pullback_range = bar["Close"] - pullback_extreme
                        stop_distance = max(
                            abs(pullback_range) + self.atr_stop_multiplier * bar_atr * 0.5,
                            self.atr_stop_multiplier * bar_atr
                        )

                        # Target: target_rr * stop distance from entry
                        target_distance = self.target_rr * stop_distance

                        # Signal strength: momentum score normalized
                        signal_strength = min(
                            stats["abs_momentum_score"] / 3.0, 1.0
                        ) * min(vol_ratio / 2.0, 1.0)

                        signals.append({
                            "date": post_momentum_bars.index[i].strftime("%Y-%m-%d"),
                            "time": post_momentum_bars.index[i].strftime("%H:%M"),
                            "direction": "long",
                            "stop_distance": round(stop_distance, 2),
                            "target_distance": round(target_distance, 2),
                            "signal_strength": round(signal_strength, 3),
                            "signal_time": post_momentum_bars.index[i],
                            "momentum_score": round(stats["momentum_score"], 3),
                            "range_high": round(range_high, 2),
                            "range_low": round(range_low, 2),
                            "range_size": round(range_size, 2),
                            "pullback_extreme": round(pullback_extreme, 2),
                            "pullback_depth_pct": round(pullback_depth, 3),
                            "vol_ratio": round(vol_ratio, 3),
                            "atr": round(bar_atr, 2),
                        })
                        trades_today += 1
                        # Reset pullback tracking after entry
                        pullback_detected = False
                        pullback_extreme = None

                else:  # direction == "short"
                    # For short momentum: look for pullback (rally from range_low)
                    pullback_depth = (prev_bar["High"] - range_low) / range_size

                    if (pullback_depth >= self.pullback_pct_min and
                            pullback_depth <= self.pullback_pct_max):
                        pullback_detected = True
                        if pullback_extreme is None or prev_bar["High"] > pullback_extreme:
                            pullback_extreme = prev_bar["High"]

                    # Entry: after pullback, bar resumes direction (lower low than prev bar)
                    if pullback_detected and bar["Low"] < prev_bar["Low"]:
                        # Skip if outside entry window
                        if bar_time < self.entry_start:
                            continue

                        # Skip doji entry bars (anti-leakage)
                        if bar["Open"] == bar["Close"]:
                            continue

                        # Stop: use ATR-based distance (engine anchors to actual entry)
                        pullback_range = pullback_extreme - bar["Close"]
                        stop_distance = max(
                            abs(pullback_range) + self.atr_stop_multiplier * bar_atr * 0.5,
                            self.atr_stop_multiplier * bar_atr
                        )

                        # Target: target_rr * stop distance from entry
                        target_distance = self.target_rr * stop_distance

                        signal_strength = min(
                            stats["abs_momentum_score"] / 3.0, 1.0
                        ) * min(vol_ratio / 2.0, 1.0)

                        signals.append({
                            "date": post_momentum_bars.index[i].strftime("%Y-%m-%d"),
                            "time": post_momentum_bars.index[i].strftime("%H:%M"),
                            "direction": "short",
                            "stop_distance": round(stop_distance, 2),
                            "target_distance": round(target_distance, 2),
                            "signal_strength": round(signal_strength, 3),
                            "signal_time": post_momentum_bars.index[i],
                            "momentum_score": round(stats["momentum_score"], 3),
                            "range_high": round(range_high, 2),
                            "range_low": round(range_low, 2),
                            "range_size": round(range_size, 2),
                            "pullback_extreme": round(pullback_extreme, 2),
                            "pullback_depth_pct": round(pullback_depth, 3),
                            "vol_ratio": round(vol_ratio, 3),
                            "atr": round(bar_atr, 2),
                        })
                        trades_today += 1
                        pullback_detected = False
                        pullback_extreme = None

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

    strategy = MomentumBreakout()
    print("Running backtest with default parameters...")
    results = strategy.backtest(df)

    print(f"\n=== Intraday Momentum Breakout Results ===")
    print(f"  Trades:        {results['trades']}")
    print(f"  Win Rate:      {results['win_rate']:.1%}")
    print(f"  Profit Factor: {results['profit_factor']:.2f}")
    print(f"  Sharpe:        {results['sharpe']:.2f}")
    print(f"  Max Drawdown:  ${results['max_drawdown']:.2f}")
    print(f"  EV/Trade:      ${results['ev_per_trade']:.2f}")
    print(f"  Total PnL:     ${results['total_pnl']:.2f}")

    notes = []

    if results['trade_log']:
        from collections import Counter
        reasons = Counter(t['exit_reason'] for t in results['trade_log'])
        print(f"  Exit Reasons:  {dict(reasons)}")

        # Direction breakdown
        long_trades = [t for t in results['trade_log'] if t['direction'] == 'long']
        short_trades = [t for t in results['trade_log'] if t['direction'] == 'short']
        print(f"  Long trades:   {len(long_trades)}, Short trades: {len(short_trades)}")

    # If fewer than 15 trades, try relaxed parameters
    if results["trades"] < 15:
        notes.append(
            f"Default parameters generated only {results['trades']} trades. "
            "The momentum breakout with pullback is inherently selective — "
            "requires strong directional move, volume confirmation, AND a "
            "pullback within the narrow 10:00-11:00 ET window. "
            "Trying relaxed parameters."
        )
        print(f"\n  Note: Only {results['trades']} trades. Trying relaxed parameters...")

        adjusted_configs = [
            {"min_momentum_score": 0.5, "pullback_pct_min": 0.20,
             "pullback_pct_max": 0.70, "entry_end_override": None},
            {"min_momentum_score": 0.5, "pullback_pct_min": 0.15,
             "pullback_pct_max": 0.75, "volume_confirmation": 1.0},
        ]

        best_results = results
        best_strategy = strategy

        for adj_params in adjusted_configs:
            entry_end_override = adj_params.pop("entry_end_override", None)
            adj_strategy = MomentumBreakout(**adj_params)
            adj_results = adj_strategy.backtest(df)

            notes.append(
                f"Params {adj_params}: {adj_results['trades']} trades, "
                f"EV=${adj_results['ev_per_trade']:.2f}"
            )
            print(f"    Adjusted: {adj_results['trades']} trades, "
                  f"EV=${adj_results['ev_per_trade']:.2f}")

            if adj_results["trades"] > best_results["trades"]:
                best_results = adj_results
                best_strategy = adj_strategy

        results = best_results
        strategy = best_strategy

        if results["trades"] < 15:
            notes.append(
                f"Best adjusted params generated {results['trades']} trades. "
                "This is expected: the pullback-after-momentum pattern with "
                "10:00-11:00 entry window is structurally rare on 60-day data. "
                "The strategy is highly selective by design."
            )

    # Save results
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "strategies", "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "momentum_breakout_results.json")

    save_results = results.copy()
    save_results["strategy"] = "MomentumBreakout"
    save_results["parameters"] = {
        "momentum_period_bars": strategy.momentum_period_bars,
        "min_momentum_score": strategy.min_momentum_score,
        "pullback_pct_min": strategy.pullback_pct_min,
        "pullback_pct_max": strategy.pullback_pct_max,
        "atr_stop_multiplier": strategy.atr_stop_multiplier,
        "target_rr": strategy.target_rr,
        "atr_period": strategy.atr_period,
        "volume_confirmation": strategy.volume_confirmation,
        "volume_lookback_days": strategy.volume_lookback_days,
        "contracts": strategy.contracts,
        "max_trades_per_day": strategy.max_trades_per_day,
    }
    save_results["data_range"] = {
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "bars": len(df),
    }
    if notes:
        save_results["notes"] = notes

    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)

    print(f"\nResults saved to {results_path}")
    return results


if __name__ == "__main__":
    run_and_save()
