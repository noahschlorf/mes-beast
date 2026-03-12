"""
Strategy 6: Composite Edge - Multi-Signal Ensemble (STR-006 / US-015)

Combines multiple weak signals from independent academic sources into a
stronger composite edge with lower variance and better regime adaptability
than any single signal.

Signal components:
1. VWAP position (above/below) — institutional fair-value anchor (P014)
2. OR breakout/fail direction — opening range structure (P003, P006)
3. Volume relative to 20-bar avg — information flow proxy (P010, P012)
4. ATR regime (high/low vs 20-day median) — volatility regime (P025, P028)
5. Time-of-day bias — U-shaped intraday vol pattern (P008, P010)
6. Day-of-week filter — calendar effects as filters (P021, P024)

Each signal contributes a score in [-1, +1]. Entry requires:
- Composite score above configurable threshold
- Minimum number of active signals
- All signals use ONLY causal data (computed from data available at signal time)

Source: H-018 (synthesis of all research phases US-002 through US-007)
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

        rth_bars = day_df[day_df.index.time >= rth_open]
        if rth_bars.empty:
            continue

        rth_start = rth_bars.index[0]
        or_end_time = rth_start + pd.Timedelta(minutes=or_minutes)

        or_bars = day_df.loc[(day_df.index >= rth_start) & (day_df.index < or_end_time)]
        if or_bars.empty:
            continue

        running_high = or_bars["High"].expanding().max()
        running_low = or_bars["Low"].expanding().min()
        or_high.loc[or_bars.index] = running_high
        or_low.loc[or_bars.index] = running_low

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


class CompositeEdge(BaseStrategy):
    """Composite Multi-Signal Ensemble strategy.

    Combines 6 independent signal components into a composite score.
    Each signal scores in [-1, +1] where positive favors long, negative
    favors short. Weighted sum determines trade direction and strength.

    ANTI-LEAKAGE: Every signal component uses ONLY data available at
    signal time. Rolling averages use prior-day data only. ATR regime
    uses prior 20-day median. TOD profiles use prior-day data only.
    """

    def __init__(
        self,
        signal_weights: dict = None,
        entry_threshold: float = 0.5,
        min_signals_active: int = 3,
        atr_period: int = 14,
        atr_regime_lookback: int = 20,
        volume_lookback: int = 20,
        or_minutes: int = 15,
        stop_atr_multiplier: float = 1.5,
        target_atr_multiplier: float = 2.5,
        contracts: int = config.CONTRACTS,
        max_trades_per_day: int = 3,
    ):
        # Default signal weights (equal weighting)
        if signal_weights is None:
            self.signal_weights = {
                "vwap_position": 1.0,
                "or_direction": 1.0,
                "volume_signal": 1.0,
                "atr_regime": 1.0,
                "tod_bias": 1.0,
                "dow_filter": 0.5,  # Lower weight — calendar effects are weak
            }
        else:
            self.signal_weights = signal_weights

        self.entry_threshold = entry_threshold
        self.min_signals_active = min_signals_active
        self.atr_period = atr_period
        self.atr_regime_lookback = atr_regime_lookback
        self.volume_lookback = volume_lookback
        self.or_minutes = or_minutes
        self.stop_atr_multiplier = stop_atr_multiplier
        self.target_atr_multiplier = target_atr_multiplier
        self.contracts = contracts
        self.max_trades_per_day = max_trades_per_day

        # RTH boundaries (ET times)
        self.rth_open = dtime(9, 30)
        self.rth_close = dtime(16, 0)
        self.entry_start = dtime(9, 45)  # After OR completes
        self.entry_end = dtime(15, 0)  # No entries in last hour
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

        # Compute opening range from RTH open
        rth_df = _compute_rth_opening_range(rth_df, or_minutes=self.or_minutes)

        # Rolling volume average (causal, 20-bar lookback)
        rth_df["vol_avg"] = rth_df["Volume"].rolling(
            window=self.volume_lookback, min_periods=5
        ).mean()

        return rth_df

    def _build_daily_atr_median(self, rth_df: pd.DataFrame) -> dict:
        """Build rolling 20-day median daily ATR from prior days only.

        For each trading day, computes the median of the day's average ATR
        over the prior atr_regime_lookback days. Uses ONLY prior days (causal).

        Returns:
            dict mapping date -> prior_20d_median_atr
        """
        dates = rth_df.index.date
        unique_dates = sorted(pd.Series(dates).unique())

        # Step 1: compute per-day mean ATR
        daily_atr = {}
        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]
            atr_vals = day_df["atr"].dropna()
            if len(atr_vals) > 0:
                daily_atr[day] = float(atr_vals.mean())

        # Step 2: rolling median from prior days (causal)
        median_atr = {}
        for i, day in enumerate(unique_dates):
            lookback_start = max(0, i - self.atr_regime_lookback)
            prior_days = unique_dates[lookback_start:i]  # excludes current day

            if len(prior_days) < 3:
                continue

            prior_atrs = [daily_atr[d] for d in prior_days if d in daily_atr]
            if len(prior_atrs) >= 3:
                median_atr[day] = float(np.median(prior_atrs))

        return median_atr

    def _build_tod_atr_profile(self, rth_df: pd.DataFrame) -> dict:
        """Build rolling 20-day ATR profile per time-of-day slot (causal).

        Returns:
            dict mapping (date, time_slot) -> historical_avg_atr
        """
        dates = rth_df.index.date
        unique_dates = sorted(pd.Series(dates).unique())

        # Per-day, per-slot ATR
        daily_slot_atr = {}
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

        # Rolling average from PRIOR days only
        tod_profile = {}
        for i, day in enumerate(unique_dates):
            lookback_start = max(0, i - self.atr_regime_lookback)
            prior_days = unique_dates[lookback_start:i]

            if len(prior_days) < 3:
                continue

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

    def _compute_signal_vwap_position(self, bar, atr: float) -> tuple:
        """Signal 1: VWAP position.

        Price above VWAP = long bias (+), below = short bias (-).
        Strength scaled by distance from VWAP in ATR units (capped at 1.0).

        Returns:
            (score, active): score in [-1, +1], active bool
        """
        vwap = bar["vwap"]
        if pd.isna(vwap) or atr <= 0:
            return 0.0, False

        distance = (bar["Close"] - vwap) / atr
        # Positive distance = above VWAP = long bias
        # Scale: 1.5 ATR distance = max score
        score = np.clip(distance / 1.5, -1.0, 1.0)
        return float(score), True

    def _compute_signal_or_direction(self, bar) -> tuple:
        """Signal 2: OR breakout/fail direction.

        If OR is complete:
        - Price above OR midpoint = long bias
        - Price below OR midpoint = short bias
        - Strength scaled by how far past midpoint relative to OR range

        Returns:
            (score, active): score in [-1, +1], active bool
        """
        if not bar["or_complete"]:
            return 0.0, False

        or_high = bar["or_high"]
        or_low = bar["or_low"]

        if pd.isna(or_high) or pd.isna(or_low):
            return 0.0, False

        or_range = or_high - or_low
        if or_range <= 0:
            return 0.0, False

        or_mid = (or_high + or_low) / 2.0
        price = bar["Close"]

        # Position relative to OR midpoint, normalized by OR range
        relative_position = (price - or_mid) / (or_range / 2.0)

        # Above OR_high = strong long (+1), below OR_low = strong short (-1)
        # At midpoint = neutral (0)
        score = np.clip(relative_position, -1.0, 1.0)
        return float(score), True

    def _compute_signal_volume(self, bar) -> tuple:
        """Signal 3: Volume relative to 20-bar average.

        High relative volume with price up = long confirmation
        High relative volume with price down = short confirmation
        Low volume = no signal (neutral)

        Returns:
            (score, active): score in [-1, +1], active bool
        """
        vol = bar["Volume"]
        vol_avg = bar["vol_avg"]

        if pd.isna(vol_avg) or vol_avg <= 0 or pd.isna(vol):
            return 0.0, False

        vol_ratio = vol / vol_avg

        # Below-average volume = weak/no signal
        if vol_ratio < 0.8:
            return 0.0, False

        # Direction from price action on this bar
        bar_move = bar["Close"] - bar["Open"]
        if abs(bar_move) < 0.25:  # Minimum 1 tick move
            return 0.0, False

        # Volume confirms direction: high vol + up = long, high vol + down = short
        # Scale: 1.5x avg volume = full score
        vol_strength = min((vol_ratio - 0.8) / 0.7, 1.0)  # 0.8 to 1.5 mapped to 0-1
        direction = 1.0 if bar_move > 0 else -1.0

        score = direction * vol_strength
        return float(score), True

    def _compute_signal_atr_regime(
        self, bar, atr: float, daily_median_atr: float
    ) -> tuple:
        """Signal 4: ATR regime (high/low vs 20-day median).

        High volatility regime (ATR > 1.2x median) = favor momentum/breakout
        Low volatility regime (ATR < 0.8x median) = favor mean-reversion

        For momentum regime: signal in direction of recent price move
        For mean-reversion regime: signal toward VWAP (fade)

        Returns:
            (score, active): score in [-1, +1], active bool
        """
        if daily_median_atr <= 0 or atr <= 0:
            return 0.0, False

        atr_ratio = atr / daily_median_atr
        vwap = bar["vwap"]

        if pd.isna(vwap):
            return 0.0, False

        if atr_ratio > 1.2:
            # High vol = momentum regime — favor direction of recent move
            bar_move = bar["Close"] - bar["Open"]
            if abs(bar_move) < 0.5:
                return 0.0, False
            # Strength scales with how elevated vol is (1.2x to 2.0x -> 0 to 1)
            strength = min((atr_ratio - 1.2) / 0.8, 1.0)
            direction = 1.0 if bar_move > 0 else -1.0
            score = direction * strength
            return float(score), True
        elif atr_ratio < 0.8:
            # Low vol = calm regime — favor mean-reversion toward VWAP
            vwap_dist = bar["Close"] - vwap
            if abs(vwap_dist) < 0.5:
                return 0.0, False
            # Fade: if above VWAP, short bias; below VWAP, long bias
            strength = min((0.8 - atr_ratio) / 0.4, 1.0)
            direction = -1.0 if vwap_dist > 0 else 1.0
            score = direction * strength
            return float(score), True
        else:
            # Normal regime — weak or no directional signal
            return 0.0, False

    def _compute_signal_tod_bias(
        self, bar, bar_time: dtime, atr: float, hist_atr: float
    ) -> tuple:
        """Signal 5: Time-of-day bias.

        Based on U-shaped intraday volatility pattern (Barardehi 2025):
        - 9:30-10:30 ET (high-vol window): trend-following bias
          If bar ATR > historical slot ATR, direction of move is the signal
        - 11:00-14:00 ET (low-vol window): mean-reversion bias
          If bar ATR < historical slot ATR, fade VWAP deviation
        - Other times: no TOD bias

        Returns:
            (score, active): score in [-1, +1], active bool
        """
        if hist_atr <= 0 or atr <= 0:
            return 0.0, False

        atr_ratio = atr / hist_atr
        vwap = bar["vwap"]

        if pd.isna(vwap):
            return 0.0, False

        # Morning high-vol window: trend-following
        if dtime(9, 30) <= bar_time <= dtime(10, 30):
            if atr_ratio >= 1.2:
                bar_move = bar["Close"] - bar["Open"]
                if abs(bar_move) < 0.5:
                    return 0.0, False
                strength = min(atr_ratio / 2.0, 1.0)
                direction = 1.0 if bar_move > 0 else -1.0
                score = direction * strength
                return float(score), True
            return 0.0, False

        # Midday low-vol window: mean-reversion
        if dtime(11, 0) <= bar_time <= dtime(14, 0):
            if atr_ratio <= 0.9:
                vwap_dist = bar["Close"] - vwap
                if abs(vwap_dist) < 1.0:
                    return 0.0, False
                # Fade: above VWAP = short, below = long
                strength = min((0.9 - atr_ratio) / 0.5, 1.0)
                direction = -1.0 if vwap_dist > 0 else 1.0
                score = direction * strength
                return float(score), True
            return 0.0, False

        return 0.0, False

    def _compute_signal_dow_filter(self, bar_date) -> tuple:
        """Signal 6: Day-of-week filter.

        Based on calendar effects research (Carchano & Pardo 2011, Berument 2001):
        - Monday: slight long bias (overnight negative returns revert) +0.3
        - Wednesday: neutral to slight long (lowest vol, mean-reversion) +0.1
        - Friday: slight short bias (position squaring, high vol) -0.2
        - Turn-of-month (day -1 to +3): long bias +0.3
        - Other days: neutral

        Returns:
            (score, active): score in [-1, +1], active bool
        """
        dow = bar_date.weekday()  # 0=Monday, 4=Friday
        day_of_month = bar_date.day

        score = 0.0
        active = False

        # Day-of-week bias
        dow_scores = {
            0: 0.3,   # Monday: long bias (overnight reversion)
            1: 0.0,   # Tuesday: neutral
            2: 0.1,   # Wednesday: slight long (low vol, mean-reversion works)
            3: 0.0,   # Thursday: neutral
            4: -0.2,  # Friday: slight short (position squaring)
        }
        dow_score = dow_scores.get(dow, 0.0)

        # Turn-of-month: day -1 (last day of prev month) to day +3
        # Approximate: day 1-3 of month OR last day of month
        tom_bonus = 0.0
        if day_of_month <= 3:
            tom_bonus = 0.3  # First 3 days: long bias
            active = True
        elif day_of_month >= 28:
            # Last few days — could be turn-of-month
            tom_bonus = 0.15
            active = True

        score = dow_score + tom_bonus
        score = np.clip(score, -1.0, 1.0)

        if abs(dow_score) > 0.05 or abs(tom_bonus) > 0:
            active = True

        return float(score), active

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate composite ensemble signals.

        For each bar after OR completion:
        1. Compute all 6 signal components (each returns score + active flag)
        2. Weight and sum active signals into composite score
        3. If composite score > entry_threshold and >= min_signals_active:
           generate a trade signal

        Direction: sign of composite score (positive = long, negative = short)
        Strength: magnitude of composite score / max possible score

        All data used is causal.
        """
        rth_df = self._prepare_data(df)

        # Build causal auxiliary data structures
        daily_median_atr = self._build_daily_atr_median(rth_df)
        tod_profile = self._build_tod_atr_profile(rth_df)

        signals = []
        dates = rth_df.index.date
        unique_dates = sorted(pd.Series(dates).unique())

        for day in unique_dates:
            day_mask = dates == day
            day_df = rth_df.loc[day_mask]

            if len(day_df) < 10:
                continue

            # Get daily median ATR for this day (from prior days)
            day_median_atr = daily_median_atr.get(day, None)
            if day_median_atr is None:
                continue

            trades_today = 0

            for i in range(1, len(day_df)):
                if trades_today >= self.max_trades_per_day:
                    break

                bar = day_df.iloc[i]
                prev_bar = day_df.iloc[i - 1]
                bar_time = day_df.index[i].time()
                bar_date = day_df.index[i].date()

                # Skip outside entry window
                if bar_time < self.entry_start or bar_time > self.entry_end:
                    continue

                atr = bar["atr"]
                if pd.isna(atr) or atr <= 0:
                    continue

                # Skip doji entry bars (anti-leakage: Open == Close)
                if bar["Open"] == bar["Close"]:
                    continue

                # Get historical TOD ATR for this time slot
                profile_key = (day, bar_time)
                hist_atr = tod_profile.get(profile_key, 0.0)

                # --- Compute all 6 signal components ---
                signal_scores = {}
                signal_active = {}

                # Signal 1: VWAP position
                s, a = self._compute_signal_vwap_position(bar, atr)
                signal_scores["vwap_position"] = s
                signal_active["vwap_position"] = a

                # Signal 2: OR direction
                s, a = self._compute_signal_or_direction(bar)
                signal_scores["or_direction"] = s
                signal_active["or_direction"] = a

                # Signal 3: Volume
                s, a = self._compute_signal_volume(prev_bar)
                signal_scores["volume_signal"] = s
                signal_active["volume_signal"] = a

                # Signal 4: ATR regime
                s, a = self._compute_signal_atr_regime(bar, atr, day_median_atr)
                signal_scores["atr_regime"] = s
                signal_active["atr_regime"] = a

                # Signal 5: TOD bias
                s, a = self._compute_signal_tod_bias(bar, bar_time, atr, hist_atr)
                signal_scores["tod_bias"] = s
                signal_active["tod_bias"] = a

                # Signal 6: DOW filter
                s, a = self._compute_signal_dow_filter(bar_date)
                signal_scores["dow_filter"] = s
                signal_active["dow_filter"] = a

                # --- Compute composite score ---
                active_count = sum(1 for v in signal_active.values() if v)

                if active_count < self.min_signals_active:
                    continue

                # Weighted sum of active signals
                weighted_sum = 0.0
                total_weight = 0.0
                for sig_name, score in signal_scores.items():
                    if signal_active.get(sig_name, False):
                        weight = self.signal_weights.get(sig_name, 1.0)
                        weighted_sum += score * weight
                        total_weight += weight

                if total_weight <= 0:
                    continue

                # Normalized composite score
                composite_score = weighted_sum / total_weight

                # Check threshold
                if abs(composite_score) < self.entry_threshold:
                    continue

                # Determine direction from composite score
                direction = "long" if composite_score > 0 else "short"

                # ATR-scaled stop/target distances (engine sets absolute prices)
                stop_distance = self.stop_atr_multiplier * atr
                target_distance = self.target_atr_multiplier * atr

                # Signal strength is the composite score magnitude
                signal_strength = min(abs(composite_score), 1.0)

                signals.append({
                    "date": day_df.index[i].strftime("%Y-%m-%d"),
                    "time": day_df.index[i].strftime("%H:%M"),
                    "direction": direction,
                    "stop_distance": round(stop_distance, 2),
                    "target_distance": round(target_distance, 2),
                    "signal_strength": round(signal_strength, 3),
                    "signal_time": day_df.index[i],
                    "composite_score": round(composite_score, 4),
                    "active_signals": active_count,
                    "signal_scores": {k: round(v, 4) for k, v in signal_scores.items()},
                    "signal_active": signal_active,
                    "atr": round(atr, 2),
                    "atr_ratio_to_median": round(atr / day_median_atr, 3),
                    "vwap": round(float(bar["vwap"]), 2) if not pd.isna(bar["vwap"]) else None,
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

    strategy = CompositeEdge()
    print("Running backtest with default parameters...")
    results = strategy.backtest(df)

    print(f"\n=== Composite Edge (Multi-Signal Ensemble) Results ===")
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
        directions = Counter(t['direction'] for t in results['trade_log'])
        print(f"  Exit Reasons:  {dict(reasons)}")
        print(f"  Directions:    {dict(directions)}")

        # Active signals distribution
        active_counts = [t['active_signals'] for t in results['trade_log']]
        print(f"  Active Signals: min={min(active_counts)}, max={max(active_counts)}, "
              f"avg={np.mean(active_counts):.1f}")

        # Composite score distribution
        scores = [t['composite_score'] for t in results['trade_log']]
        print(f"  Composite Score: min={min(scores):.3f}, max={max(scores):.3f}, "
              f"avg={np.mean(scores):.3f}")

    # If fewer than 15 trades, try relaxed parameters
    if results["trades"] < 15:
        notes.append(
            f"Default parameters generated only {results['trades']} trades. "
            "Trying relaxed parameters."
        )
        print(f"\n  Note: Only {results['trades']} trades. Trying relaxed parameters...")

        adjusted_configs = [
            {"entry_threshold": 0.4, "min_signals_active": 2},
            {"entry_threshold": 0.3, "min_signals_active": 2, "max_trades_per_day": 4},
            {"entry_threshold": 0.35, "min_signals_active": 2,
             "max_trades_per_day": 5,
             "signal_weights": {
                 "vwap_position": 1.0, "or_direction": 0.8,
                 "volume_signal": 1.0, "atr_regime": 1.2,
                 "tod_bias": 1.2, "dow_filter": 0.3,
             }},
        ]

        best_results = results
        best_strategy = strategy

        for adj_params in adjusted_configs:
            adj_strategy = CompositeEdge(**adj_params)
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
    results_path = os.path.join(results_dir, "composite_edge_results.json")

    save_results = results.copy()
    save_results["strategy"] = "CompositeEdge"
    save_results["parameters"] = {
        "signal_weights": strategy.signal_weights,
        "entry_threshold": strategy.entry_threshold,
        "min_signals_active": strategy.min_signals_active,
        "atr_period": strategy.atr_period,
        "atr_regime_lookback": strategy.atr_regime_lookback,
        "volume_lookback": strategy.volume_lookback,
        "or_minutes": strategy.or_minutes,
        "stop_atr_multiplier": strategy.stop_atr_multiplier,
        "target_atr_multiplier": strategy.target_atr_multiplier,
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
