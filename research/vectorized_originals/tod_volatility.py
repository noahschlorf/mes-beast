"""
Strategy 5: Time-of-Day Volatility Exploitation (STR-005 / US-014)

Exploits the well-documented U-shaped intraday volatility pattern:
- Trend-following during high-vol windows (9:30-10:30 ET)
- Mean-reversion during low-vol windows (11:00-14:00 ET)

Uses rolling 20-day historical ATR profile per time-of-day slot to classify
current bar's volatility relative to its historical norm. The profile is built
ONLY from prior days (never current day) to prevent leakage.

Source papers: P010 (Barardehi & Bernhardt 2025), P008 (Andersen et al. 2023)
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


class TimeOfDayVolatility(BaseStrategy):
    """Time-of-Day Volatility Exploitation strategy.

    The hypothesis: per-trade information content declines from open to close
    (Barardehi & Bernhardt 2025). Early session (9:30-10:30 ET) is
    informationally rich — trend-following works best. Midday (11:00-14:00 ET)
    is noise-driven — mean-reversion works best.

    Uses rolling 20-day ATR profile per 5-min time-of-day slot to classify
    current bar's volatility vs its historical norm. High-vol bars relative
    to their time slot trigger trend-following; low-vol bars trigger
    mean-reversion.

    ANTI-LEAKAGE: Historical ATR profile is built ONLY from prior days,
    never including the current day's data.
    """

    def __init__(
        self,
        vol_regime_lookback: int = 20,
        entry_threshold_atr_multiple: float = 1.2,
        session_windows: dict = None,
        atr_period: int = 14,
        trend_stop_atr: float = 1.5,
        trend_target_atr: float = 2.5,
        revert_stop_atr: float = 1.5,
        revert_target_pct: float = 0.7,
        contracts: int = config.CONTRACTS,
        max_trades_per_day: int = 3,
    ):
        self.vol_regime_lookback = vol_regime_lookback
        self.entry_threshold_atr_multiple = entry_threshold_atr_multiple
        self.atr_period = atr_period
        self.trend_stop_atr = trend_stop_atr
        self.trend_target_atr = trend_target_atr
        self.revert_stop_atr = revert_stop_atr
        self.revert_target_pct = revert_target_pct
        self.contracts = contracts
        self.max_trades_per_day = max_trades_per_day

        # Default session windows (ET times)
        if session_windows is None:
            self.session_windows = {
                "high_vol_trend": {
                    "start": dtime(9, 30),
                    "end": dtime(10, 30),
                    "mode": "trend_following",
                },
                "low_vol_revert": {
                    "start": dtime(11, 0),
                    "end": dtime(14, 0),
                    "mode": "mean_reversion",
                },
            }
        else:
            self.session_windows = session_windows

        # RTH boundaries
        self.rth_open = dtime(9, 30)
        self.rth_close = dtime(16, 0)
        self.session_close = dtime(15, 45)  # Force close all positions

        self._metrics = {}

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data: convert to Eastern, filter RTH, add indicators."""
        df = _to_eastern(df)

        # Compute ATR on all data for robust estimate
        df["atr"] = compute_atr(df, period=self.atr_period)

        # Filter to RTH only (9:30-16:00 ET)
        rth_mask = (df.index.time >= self.rth_open) & (df.index.time <= self.rth_close)
        rth_df = df.loc[rth_mask].copy()

        # Compute VWAP on RTH data (resets daily)
        rth_df["vwap"] = compute_vwap(rth_df)

        return rth_df

    def _build_tod_atr_profile(self, rth_df: pd.DataFrame) -> dict:
        """Build rolling time-of-day ATR profile from prior days only.

        For each trading day, builds a profile of average ATR at each
        5-min time slot using ONLY data from the prior vol_regime_lookback
        days. This ensures no current-day data leaks into the profile.

        Returns:
            dict mapping (date, time_slot) -> historical_avg_atr
            where time_slot is a time object (HH:MM).
        """
        dates = rth_df.index.date
        unique_dates = sorted(pd.Series(dates).unique())

        # Step 1: compute per-day, per-time-slot ATR values
        # For each day and each 5-min time slot, store the bar's ATR
        daily_slot_atr = {}  # {date: {time_slot: atr_value}}
        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]
            slot_atrs = {}
            for idx in day_df.index:
                t = idx.time()
                atr_val = day_df.loc[idx, "atr"]
                if not pd.isna(atr_val) and atr_val > 0:
                    slot_atrs[t] = float(atr_val)
            daily_slot_atr[day] = slot_atrs

        # Step 2: build rolling average from PRIOR days only (causal)
        tod_profile = {}  # {(date, time_slot): avg_atr}
        for i, day in enumerate(unique_dates):
            # Lookback window: prior vol_regime_lookback days
            lookback_start = max(0, i - self.vol_regime_lookback)
            prior_days = unique_dates[lookback_start:i]  # excludes current day

            if len(prior_days) < 3:
                # Need minimum 3 prior days for stable average
                continue

            # For each time slot, compute average ATR across prior days
            all_slots = set()
            for pd_day in prior_days:
                all_slots.update(daily_slot_atr.get(pd_day, {}).keys())

            for slot in all_slots:
                slot_values = []
                for pd_day in prior_days:
                    if slot in daily_slot_atr.get(pd_day, {}):
                        slot_values.append(daily_slot_atr[pd_day][slot])
                if len(slot_values) >= 2:
                    tod_profile[(day, slot)] = np.mean(slot_values)

        return tod_profile

    def _get_window_mode(self, bar_time: dtime) -> str:
        """Determine which trading mode applies to the given time.

        Returns 'trend_following', 'mean_reversion', or 'none'.
        """
        for window in self.session_windows.values():
            if window["start"] <= bar_time <= window["end"]:
                return window["mode"]
        return "none"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate time-of-day volatility exploitation signals.

        Logic:
        1. Build rolling 20-day ATR profile per time-of-day slot (prior days only)
        2. For each bar, classify its ATR vs historical time-slot ATR
        3. During high-vol window (9:30-10:30): trend-following entries
           - Bar ATR >= threshold * historical_slot_ATR -> strong directional move
           - Enter in direction of the current bar's move
        4. During low-vol window (11:00-14:00): mean-reversion entries
           - Price extended from VWAP (>= 1.5x ATR) AND bar ATR is below
             historical slot ATR -> exhaustion in low-info environment
           - Enter toward VWAP

        All data used is causal.
        """
        rth_df = self._prepare_data(df)

        # Build time-of-day ATR profile from prior days only
        tod_profile = self._build_tod_atr_profile(rth_df)

        signals = []
        dates = rth_df.index.date
        unique_dates = sorted(pd.Series(dates).unique())

        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]

            if len(day_df) < 10:
                continue

            trades_today = 0

            for i in range(1, len(day_df)):
                if trades_today >= self.max_trades_per_day:
                    break

                bar = day_df.iloc[i]
                prev_bar = day_df.iloc[i - 1]
                bar_time = day_df.index[i].time()
                bar_atr = bar["atr"]

                if pd.isna(bar_atr) or bar_atr <= 0:
                    continue

                # Skip doji entry bars (anti-leakage: Open == Close)
                if bar["Open"] == bar["Close"]:
                    continue

                # Determine trading mode for this time slot
                mode = self._get_window_mode(bar_time)
                if mode == "none":
                    continue

                # Look up historical ATR for this time slot
                profile_key = (day, bar_time)
                if profile_key not in tod_profile:
                    continue
                hist_atr = tod_profile[profile_key]

                if hist_atr <= 0:
                    continue

                # ATR ratio: current bar's ATR vs historical slot ATR
                atr_ratio = bar_atr / hist_atr

                bar_vwap = bar["vwap"]
                if pd.isna(bar_vwap) or bar_vwap <= 0:
                    continue

                # VWAP distance in ATR units
                vwap_distance = (bar["Close"] - bar_vwap) / bar_atr
                abs_vwap_distance = abs(vwap_distance)

                if mode == "trend_following":
                    # High-vol window: trend-following
                    # Condition: bar's ATR >= threshold * historical slot ATR
                    # This indicates above-normal volatility = informational move
                    if atr_ratio < self.entry_threshold_atr_multiple:
                        continue

                    # Determine direction from recent price action
                    # Use prev bar's close-to-close direction
                    bar_move = bar["Close"] - prev_bar["Close"]
                    if abs(bar_move) < 0.5:  # Minimum 0.5 pt move
                        continue

                    direction = "long" if bar_move > 0 else "short"

                    # ATR-scaled stop/target distances (engine sets absolute prices)
                    stop_distance = self.trend_stop_atr * bar_atr
                    target_distance = self.trend_target_atr * bar_atr

                    signal_strength = min(atr_ratio / 2.0, 1.0)

                    signals.append({
                        "date": day_df.index[i].strftime("%Y-%m-%d"),
                        "time": day_df.index[i].strftime("%H:%M"),
                        "direction": direction,
                        "stop_distance": round(stop_distance, 2),
                        "target_distance": round(target_distance, 2),
                        "signal_strength": round(signal_strength, 3),
                        "signal_time": day_df.index[i],
                        "mode": "trend_following",
                        "atr_ratio": round(atr_ratio, 3),
                        "hist_atr": round(hist_atr, 4),
                        "bar_atr": round(bar_atr, 4),
                        "vwap_distance_atr": round(vwap_distance, 3),
                        "atr": round(bar_atr, 2),
                    })
                    trades_today += 1

                elif mode == "mean_reversion":
                    # Low-vol window: mean-reversion toward VWAP
                    # Condition 1: price extended from VWAP (>= 1.5x ATR distance)
                    if abs_vwap_distance < 1.5:
                        continue

                    # Condition 2: bar ATR is BELOW historical slot ATR
                    # (low relative vol = noise environment = mean-reversion favored)
                    if atr_ratio > 1.0 / self.entry_threshold_atr_multiple:
                        continue

                    # Condition 3: check declining volume (exhaustion)
                    if i >= 3:
                        vol_declining = (
                            day_df.iloc[i - 1]["Volume"] < day_df.iloc[i - 2]["Volume"]
                            and day_df.iloc[i - 2]["Volume"] < day_df.iloc[i - 3]["Volume"]
                        )
                        if not vol_declining:
                            continue
                    else:
                        continue

                    # Don't fade extreme moves (>4x ATR from VWAP)
                    if abs_vwap_distance > 4.0:
                        continue

                    # Direction: toward VWAP
                    direction = "short" if vwap_distance > 0 else "long"

                    # Stop: ATR-scaled away from VWAP
                    stop_distance = self.revert_stop_atr * bar_atr
                    # Target: portion of distance back to VWAP (use Close as ref)
                    vwap_pts_distance = abs(bar["Close"] - bar_vwap)
                    target_distance = self.revert_target_pct * vwap_pts_distance

                    signal_strength = min(abs_vwap_distance / 3.0, 1.0) * (
                        1.0 - min(atr_ratio, 1.0)
                    )

                    signals.append({
                        "date": day_df.index[i].strftime("%Y-%m-%d"),
                        "time": day_df.index[i].strftime("%H:%M"),
                        "direction": direction,
                        "stop_distance": round(stop_distance, 2),
                        "target_distance": round(target_distance, 2),
                        "signal_strength": round(signal_strength, 3),
                        "signal_time": day_df.index[i],
                        "mode": "mean_reversion",
                        "atr_ratio": round(atr_ratio, 3),
                        "hist_atr": round(hist_atr, 4),
                        "bar_atr": round(bar_atr, 4),
                        "vwap_distance_atr": round(vwap_distance, 3),
                        "atr": round(bar_atr, 2),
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

    strategy = TimeOfDayVolatility()
    print("Running backtest with default parameters...")
    results = strategy.backtest(df)

    print(f"\n=== Time-of-Day Volatility Exploitation Results ===")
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
        modes = Counter(t['mode'] for t in results['trade_log'])
        print(f"  Exit Reasons:  {dict(reasons)}")
        print(f"  Trade Modes:   {dict(modes)}")

        # Mode breakdown
        for mode_name in ["trend_following", "mean_reversion"]:
            mode_trades = [t for t in results['trade_log'] if t['mode'] == mode_name]
            if mode_trades:
                mode_pnls = [t['net_pnl'] for t in mode_trades]
                mode_wins = len([p for p in mode_pnls if p > 0])
                print(f"  {mode_name}: {len(mode_trades)} trades, "
                      f"WR={mode_wins/len(mode_trades):.1%}, "
                      f"EV=${np.mean(mode_pnls):.2f}")

        # Direction breakdown
        long_trades = [t for t in results['trade_log'] if t['direction'] == 'long']
        short_trades = [t for t in results['trade_log'] if t['direction'] == 'short']
        print(f"  Long trades:   {len(long_trades)}, Short trades: {len(short_trades)}")

    # If fewer than 15 trades, try relaxed parameters
    if results["trades"] < 15:
        notes.append(
            f"Default parameters generated only {results['trades']} trades. "
            "Trying relaxed parameters."
        )
        print(f"\n  Note: Only {results['trades']} trades. Trying relaxed parameters...")

        adjusted_configs = [
            {"entry_threshold_atr_multiple": 1.0, "max_trades_per_day": 4},
            {"entry_threshold_atr_multiple": 0.9, "max_trades_per_day": 5,
             "revert_stop_atr": 2.0},
        ]

        best_results = results
        best_strategy = strategy

        for adj_params in adjusted_configs:
            adj_strategy = TimeOfDayVolatility(**adj_params)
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

    # Save results
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "strategies", "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "tod_volatility_results.json")

    save_results = results.copy()
    save_results["strategy"] = "TimeOfDayVolatility"
    save_results["parameters"] = {
        "vol_regime_lookback": strategy.vol_regime_lookback,
        "entry_threshold_atr_multiple": strategy.entry_threshold_atr_multiple,
        "session_windows": {
            k: {"start": str(v["start"]), "end": str(v["end"]), "mode": v["mode"]}
            for k, v in strategy.session_windows.items()
        },
        "atr_period": strategy.atr_period,
        "trend_stop_atr": strategy.trend_stop_atr,
        "trend_target_atr": strategy.trend_target_atr,
        "revert_stop_atr": strategy.revert_stop_atr,
        "revert_target_pct": strategy.revert_target_pct,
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
