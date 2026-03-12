"""
Strategy 3: Failed Breakout Fade with Volume Divergence (STR-003 / US-012)

Enters when OR breakouts fail with volume divergence confirmation:
- Price breaks OR high/low, then closes back inside range within N bars
- Volume on breakout bar is below 20-bar average (weak breakout)
- VWAP position confirms fade direction

Source papers: P006 (Holmberg et al. 2013), P014 (Zarattini & Aziz 2023),
              P016 (Safari & Schmidhuber 2025)
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import time as dtime

from strategies.base_strategy import BaseStrategy
from data.preparer import compute_vwap, compute_atr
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


class FailedBreakoutFade(BaseStrategy):
    """Failed Breakout Fade strategy with volume divergence confirmation.

    Fades OR breakouts that fail to sustain on below-average volume.
    The hypothesis: weak breakouts (low volume) that close back inside
    the OR range are false signals, and price will revert toward VWAP.
    """

    def __init__(
        self,
        breakout_threshold_pts: float = 0.5,
        max_bars_to_fail: int = 5,
        volume_ratio_threshold: float = 0.8,
        vwap_filter: bool = True,
        or_minutes: int = 15,
        atr_stop_buffer: float = 0.5,
        atr_period: int = 14,
        volume_lookback: int = 20,
        contracts: int = config.CONTRACTS,
        max_trades_per_day: int = 3,
    ):
        self.breakout_threshold_pts = breakout_threshold_pts
        self.max_bars_to_fail = max_bars_to_fail
        self.volume_ratio_threshold = volume_ratio_threshold
        self.vwap_filter = vwap_filter
        self.or_minutes = or_minutes
        self.atr_stop_buffer = atr_stop_buffer
        self.atr_period = atr_period
        self.volume_lookback = volume_lookback
        self.contracts = contracts
        self.max_trades_per_day = max_trades_per_day

        # ET time boundaries
        self.rth_open = dtime(9, 30)
        self.rth_close = dtime(16, 0)
        self.entry_start = dtime(9, 45)  # After OR completes
        self.entry_end = dtime(14, 0)  # No entries after 14:00 ET
        self.session_close = dtime(15, 45)  # Force close all positions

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

        # Compute opening range from RTH open
        rth_df = _compute_rth_opening_range(rth_df, or_minutes=self.or_minutes)

        # Rolling volume average (causal, 20-bar lookback)
        rth_df["vol_avg"] = rth_df["Volume"].rolling(
            window=self.volume_lookback, min_periods=5
        ).mean()

        return rth_df

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate failed breakout fade signals.

        Logic:
        1. After OR completes, monitor for breakout above OR_high + threshold
           or below OR_low - threshold
        2. Track the breakout: if within max_bars_to_fail bars the price
           closes back inside the OR range, the breakout has "failed"
        3. Volume divergence: the breakout bar must have volume below
           volume_ratio_threshold * 20-bar average (weak breakout)
        4. VWAP filter: for upside failed breakout (short fade), price
           should be above VWAP; for downside failed breakout (long fade),
           price should be below VWAP
        5. Entry is on the NEXT bar after the bar that closes back inside OR

        All data used is causal — only past/current bar data.
        """
        rth_df = self._prepare_data(df)

        signals = []
        dates = rth_df.index.date
        unique_dates = pd.Series(dates).unique()

        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]

            if len(day_df) < 10:
                continue

            trades_today = 0

            # Track breakout state for this day
            # We can have multiple breakout attempts per day
            pending_breakouts = []  # list of dicts tracking active breakouts

            for i in range(1, len(day_df)):
                if trades_today >= self.max_trades_per_day:
                    break

                bar = day_df.iloc[i]
                bar_time = day_df.index[i].time()

                # Need OR to be complete
                if not bar["or_complete"]:
                    continue

                or_high = bar["or_high"]
                or_low = bar["or_low"]

                if pd.isna(or_high) or pd.isna(or_low):
                    continue

                atr = bar["atr"]
                if pd.isna(atr) or atr <= 0:
                    continue

                vol_avg = bar["vol_avg"]
                if pd.isna(vol_avg) or vol_avg <= 0:
                    continue

                # --- Detect new breakouts on current bar ---
                bar_close = bar["Close"]
                bar_vol = bar["Volume"]
                vol_ratio = bar_vol / vol_avg

                upper_breakout_level = or_high + self.breakout_threshold_pts
                lower_breakout_level = or_low - self.breakout_threshold_pts

                # Upside breakout: high exceeds upper level
                if bar["High"] > upper_breakout_level:
                    # Check if this is a WEAK breakout (low volume)
                    if vol_ratio < self.volume_ratio_threshold:
                        pending_breakouts.append({
                            "direction": "up",
                            "breakout_bar_idx": i,
                            "breakout_extreme": bar["High"],
                            "breakout_vol_ratio": vol_ratio,
                            "bars_since": 0,
                        })

                # Downside breakout: low goes below lower level
                if bar["Low"] < lower_breakout_level:
                    if vol_ratio < self.volume_ratio_threshold:
                        pending_breakouts.append({
                            "direction": "down",
                            "breakout_bar_idx": i,
                            "breakout_extreme": bar["Low"],
                            "breakout_vol_ratio": vol_ratio,
                            "bars_since": 0,
                        })

                # --- Check pending breakouts for failure ---
                still_pending = []
                for bo in pending_breakouts:
                    bo["bars_since"] += 1

                    # Skip the breakout bar itself — check subsequent bars
                    if bo["bars_since"] < 1:
                        still_pending.append(bo)
                        continue

                    # Expired: too many bars without failure
                    if bo["bars_since"] > self.max_bars_to_fail:
                        continue  # drop this breakout, it sustained

                    # Check if bar closes back inside OR range
                    closed_inside = (bar_close <= or_high) and (bar_close >= or_low)

                    if not closed_inside:
                        still_pending.append(bo)
                        continue

                    # --- Breakout has FAILED ---
                    # Signal on bar i (failure bar); engine enters on next bar
                    # Check if next bar exists and is within entry window
                    if i + 1 >= len(day_df):
                        continue

                    next_bar_time = day_df.index[i + 1].time()
                    if next_bar_time < self.entry_start or next_bar_time > self.entry_end:
                        continue

                    vwap = bar["vwap"]
                    if pd.isna(vwap):
                        continue

                    # Use failure bar's close as proxy for entry (actual
                    # entry is next bar Open, set by the engine)
                    ref_price = bar_close

                    if bo["direction"] == "up":
                        # Upside breakout failed -> SHORT fade
                        trade_dir = "short"

                        # VWAP filter: for short, price should be above VWAP
                        if self.vwap_filter and ref_price < vwap:
                            continue

                        # Stop distance: breakout extreme + buffer above ref
                        stop_distance = (
                            bo["breakout_extreme"]
                            + self.atr_stop_buffer * atr
                            - ref_price
                        )
                        stop_distance = max(stop_distance, atr * 0.5)

                        # Target distance: fade toward closer of VWAP or OR low
                        target_level = max(vwap, or_low)
                        target_distance = ref_price - target_level
                        target_distance = max(target_distance, atr * 0.5)

                    else:
                        # Downside breakout failed -> LONG fade
                        trade_dir = "long"

                        # VWAP filter: for long, price should be below VWAP
                        if self.vwap_filter and ref_price > vwap:
                            continue

                        # Stop distance: ref to breakout extreme - buffer
                        stop_distance = (
                            ref_price
                            - (bo["breakout_extreme"] - self.atr_stop_buffer * atr)
                        )
                        stop_distance = max(stop_distance, atr * 0.5)

                        # Target distance: fade toward closer of VWAP or OR high
                        target_level = min(vwap, or_high)
                        target_distance = target_level - ref_price
                        target_distance = max(target_distance, atr * 0.5)

                    # Signal strength: inverse of volume ratio
                    signal_strength = min(
                        (self.volume_ratio_threshold - bo["breakout_vol_ratio"])
                        / self.volume_ratio_threshold + 0.5,
                        1.0
                    )

                    signals.append({
                        "date": day_df.index[i].strftime("%Y-%m-%d"),
                        "time": day_df.index[i].strftime("%H:%M"),
                        "direction": trade_dir,
                        "stop_distance": round(stop_distance, 2),
                        "target_distance": round(target_distance, 2),
                        "signal_strength": round(signal_strength, 3),
                        "signal_time": day_df.index[i],
                        "or_high": round(or_high, 2),
                        "or_low": round(or_low, 2),
                        "or_range": round(or_high - or_low, 2),
                        "vwap": round(vwap, 2),
                        "breakout_direction": bo["direction"],
                        "breakout_vol_ratio": round(bo["breakout_vol_ratio"], 3),
                        "bars_to_fail": bo["bars_since"],
                        "atr": round(atr, 2),
                    })
                    trades_today += 1
                    # Don't keep tracking this breakout after generating a signal
                    continue

                pending_breakouts = still_pending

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
    """Fetch ES=F 5-min 60d data, run backtest, and save results.

    If fewer than 15 trades with default params, tries adjusted parameters
    and documents reason in results JSON 'notes' field.
    """
    from data.fetcher import fetch_es_data

    print("Fetching ES=F 5-min 60d data...")
    df = fetch_es_data(interval="5m", period="60d")
    print(f"  Got {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Run with default parameters first
    strategy = FailedBreakoutFade()
    print("Running backtest with default parameters...")
    results = strategy.backtest(df)

    notes = []
    param_sets_tried = [{
        "breakout_threshold_pts": 0.5,
        "max_bars_to_fail": 5,
        "volume_ratio_threshold": 0.8,
        "vwap_filter": True,
    }]

    # If fewer than 15 trades, try adjusted parameters
    if results["trades"] < 15:
        notes.append(
            f"Default parameters generated only {results['trades']} trades. "
            "Failed breakout is a relatively rare event — requires both a breakout "
            "AND its failure within N bars AND weak volume. Trying relaxed parameters."
        )

        # Try relaxed parameters: wider volume threshold, more bars to fail,
        # no VWAP filter, lower breakout threshold
        adjusted_configs = [
            {"breakout_threshold_pts": 0.25, "max_bars_to_fail": 7,
             "volume_ratio_threshold": 1.0, "vwap_filter": True},
            {"breakout_threshold_pts": 0.0, "max_bars_to_fail": 7,
             "volume_ratio_threshold": 1.0, "vwap_filter": False},
            {"breakout_threshold_pts": 0.25, "max_bars_to_fail": 10,
             "volume_ratio_threshold": 1.2, "vwap_filter": False},
        ]

        best_results = results
        best_params = param_sets_tried[0]

        for adj_params in adjusted_configs:
            param_sets_tried.append(adj_params)
            adj_strategy = FailedBreakoutFade(**adj_params)
            adj_results = adj_strategy.backtest(df)

            notes.append(
                f"Params {adj_params}: {adj_results['trades']} trades, "
                f"EV=${adj_results['ev_per_trade']:.2f}"
            )

            # Prefer more trades if still under 15, else prefer better EV
            if adj_results["trades"] > best_results["trades"]:
                best_results = adj_results
                best_params = adj_params
                strategy = adj_strategy

        results = best_results

        if results["trades"] < 15:
            notes.append(
                f"Best adjusted params still only generated {results['trades']} trades. "
                "This is expected: failed breakouts are structurally rare events on 60-day "
                "5-min data. The strategy requires a specific sequence of events "
                "(breakout -> failure -> volume divergence) that doesn't occur frequently. "
                "With longer data (730d hourly), more signals would be generated."
            )

    print(f"\n=== Failed Breakout Fade Results ===")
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

    if notes:
        print(f"\n  Notes:")
        for note in notes:
            print(f"    - {note}")

    # Save results
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "strategies", "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "failed_breakout_results.json")

    save_results = results.copy()
    save_results["strategy"] = "FailedBreakoutFade"
    save_results["parameters"] = {
        "breakout_threshold_pts": strategy.breakout_threshold_pts,
        "max_bars_to_fail": strategy.max_bars_to_fail,
        "volume_ratio_threshold": strategy.volume_ratio_threshold,
        "vwap_filter": strategy.vwap_filter,
        "or_minutes": strategy.or_minutes,
        "atr_stop_buffer": strategy.atr_stop_buffer,
        "atr_period": strategy.atr_period,
        "volume_lookback": strategy.volume_lookback,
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
    save_results["parameter_sets_tried"] = param_sets_tried

    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)

    print(f"\nResults saved to {results_path}")
    return results


if __name__ == "__main__":
    run_and_save()
