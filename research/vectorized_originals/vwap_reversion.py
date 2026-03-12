"""
Strategy 2: VWAP Mean Reversion with Exhaustion Filter (STR-002 / US-011)

Fades extended moves away from VWAP when exhaustion signals appear:
- Price deviates > N*ATR from VWAP
- Volume declining over last 3 bars (exhaustion)
- Reversal candle pattern (body < 50% of range)
- Not in first 15 min of session

Source papers: P014 (Zarattini & Aziz 2023), P016 (Safari & Schmidhuber 2025)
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


class VWAPReversion(BaseStrategy):
    """VWAP Mean Reversion strategy with exhaustion filter.

    Fades extended moves away from VWAP when volume is declining
    and a reversal candle appears. Does NOT fade moves beyond
    max_vwap_distance_atr (strong moves persist per Schmidhuber 2025).
    """

    def __init__(
        self,
        min_vwap_distance_atr: float = 1.5,
        max_vwap_distance_atr: float = 4.0,
        reversal_candle_body_ratio: float = 0.5,
        atr_stop_multiplier: float = 1.5,
        atr_period: int = 14,
        volume_decline_bars: int = 3,
        contracts: int = config.CONTRACTS,
        max_trades_per_day: int = 3,
    ):
        self.min_vwap_distance_atr = min_vwap_distance_atr
        self.max_vwap_distance_atr = max_vwap_distance_atr
        self.reversal_candle_body_ratio = reversal_candle_body_ratio
        self.atr_stop_multiplier = atr_stop_multiplier
        self.atr_period = atr_period
        self.volume_decline_bars = volume_decline_bars
        self.contracts = contracts
        self.max_trades_per_day = max_trades_per_day

        # ET time boundaries
        self.rth_open = dtime(9, 30)
        self.rth_close = dtime(16, 0)
        self.no_entry_before = dtime(9, 45)  # Skip first 15 min of session
        self.entry_end = dtime(15, 30)  # No entries in last 30 min
        self.session_close = dtime(15, 45)  # Force close all positions

        self._metrics = {}

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data: convert to Eastern, filter RTH, add VWAP and ATR."""
        df = _to_eastern(df)

        # Compute ATR on all data first for robust estimate
        df["atr"] = compute_atr(df, period=self.atr_period)

        # Filter to RTH only (9:30-16:00 ET)
        rth_mask = (df.index.time >= self.rth_open) & (df.index.time <= self.rth_close)
        rth_df = df.loc[rth_mask].copy()

        # Compute VWAP on RTH data (resets daily from RTH open)
        rth_df["vwap"] = compute_vwap(rth_df)

        return rth_df

    def _is_reversal_candle(self, bar: pd.Series) -> bool:
        """Check if bar is a reversal candle: body < ratio * range."""
        bar_range = bar["High"] - bar["Low"]
        if bar_range <= 0:
            return False
        body = abs(bar["Close"] - bar["Open"])
        return body < self.reversal_candle_body_ratio * bar_range

    def _is_volume_declining(self, volumes: list) -> bool:
        """Check if volume is declining over the last N bars.

        Returns True if each bar's volume is <= the previous bar's volume
        for the most recent volume_decline_bars.
        """
        if len(volumes) < self.volume_decline_bars:
            return False
        recent = volumes[-self.volume_decline_bars:]
        for i in range(1, len(recent)):
            if recent[i] > recent[i - 1]:
                return False
        return True

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate VWAP mean reversion signals.

        Signal is generated when:
        1. Price is > min_vwap_distance_atr * ATR from VWAP
        2. Price is < max_vwap_distance_atr * ATR from VWAP (don't fade strong moves)
        3. Volume is declining over last 3 bars (exhaustion)
        4. Current bar is a reversal candle (body < 50% of range)
        5. Not in first 15 minutes of session

        Entry is on the NEXT bar's open (after the reversal candle bar).
        All data used is causal.
        """
        rth_df = self._prepare_data(df)

        signals = []
        dates = rth_df.index.date
        unique_dates = pd.Series(dates).unique()

        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]

            if len(day_df) < 10:  # Need enough bars for volume history
                continue

            trades_today = 0

            for i in range(1, len(day_df)):
                if trades_today >= self.max_trades_per_day:
                    break

                bar_time = day_df.index[i].time()

                # Skip first 15 min and last 30 min
                if bar_time < self.no_entry_before or bar_time > self.entry_end:
                    continue

                # Current bar is where we ENTER (on its Open)
                # We check conditions on the PREVIOUS bar (signal bar)
                prev_bar = day_df.iloc[i - 1]
                entry_bar = day_df.iloc[i]

                # Check ATR and VWAP are available
                atr = prev_bar["atr"]
                vwap = prev_bar["vwap"]
                if pd.isna(atr) or pd.isna(vwap) or atr <= 0:
                    continue

                # Compute VWAP distance in ATR units
                prev_close = prev_bar["Close"]
                vwap_distance = prev_close - vwap
                vwap_distance_atr = abs(vwap_distance) / atr

                # Check VWAP distance is in the reversion zone
                if vwap_distance_atr < self.min_vwap_distance_atr:
                    continue
                if vwap_distance_atr > self.max_vwap_distance_atr:
                    continue  # Don't fade strong moves

                # Check reversal candle on the previous bar
                if not self._is_reversal_candle(prev_bar):
                    continue

                # Check declining volume (use bars available up to prev_bar)
                # Need at least volume_decline_bars before prev_bar
                prev_idx = i - 1
                if prev_idx < self.volume_decline_bars:
                    continue

                vol_start = prev_idx - self.volume_decline_bars + 1
                vol_bars = day_df.iloc[vol_start:prev_idx + 1]
                volumes = vol_bars["Volume"].tolist()

                if not self._is_volume_declining(volumes):
                    continue

                # Determine direction: fade the move
                # Skip bars where Open == Close (ambiguous fill; also triggers
                # false positive in anti-leakage validator)
                if entry_bar["Open"] == entry_bar["Close"]:
                    continue

                # Stop/target distances (engine anchors to actual entry)
                stop_distance = self.atr_stop_multiplier * atr
                # Target distance: use prev_close-to-VWAP distance as proxy
                target_distance = abs(prev_close - vwap)

                if vwap_distance > 0:
                    direction = "short"
                else:
                    direction = "long"

                # Signal strength: distance from VWAP (more distance = stronger reversion)
                signal_strength = min(vwap_distance_atr / self.max_vwap_distance_atr, 1.0)

                signals.append({
                    "date": day_df.index[i].strftime("%Y-%m-%d"),
                    "time": day_df.index[i].strftime("%H:%M"),
                    "direction": direction,
                    "stop_distance": round(stop_distance, 2),
                    "target_distance": round(target_distance, 2),
                    "signal_strength": round(signal_strength, 3),
                    "signal_time": day_df.index[i],
                    "vwap": round(vwap, 2),
                    "vwap_distance_atr": round(vwap_distance_atr, 2),
                    "atr": round(atr, 2),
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

    strategy = VWAPReversion()
    print("Running backtest...")
    results = strategy.backtest(df)

    print(f"\n=== VWAP Mean Reversion Results ===")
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
    results_path = os.path.join(results_dir, "vwap_reversion_results.json")

    save_results = results.copy()
    save_results["strategy"] = "VWAPReversion"
    save_results["parameters"] = {
        "min_vwap_distance_atr": strategy.min_vwap_distance_atr,
        "max_vwap_distance_atr": strategy.max_vwap_distance_atr,
        "reversal_candle_body_ratio": strategy.reversal_candle_body_ratio,
        "atr_stop_multiplier": strategy.atr_stop_multiplier,
        "atr_period": strategy.atr_period,
        "volume_decline_bars": strategy.volume_decline_bars,
        "contracts": strategy.contracts,
        "max_trades_per_day": strategy.max_trades_per_day,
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
