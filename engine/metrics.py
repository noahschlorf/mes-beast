"""Honest statistics and Monte Carlo simulation for Apex challenge evaluation.

Every metric here is designed to resist inflation:
  - Daily Sharpe includes zero-trade days
  - Bootstrap resamples actual trade PnLs (not parametric)
  - Monte Carlo simulates the full Apex trailing drawdown path
  - P-values test whether the edge is real vs random noise
"""

import math
import random
from typing import Optional

from engine.types import (
    Trade, DailyPnL, BacktestResult,
    APEX_STARTING_EQUITY, APEX_PROFIT_TARGET, APEX_MAX_TRAILING_DRAWDOWN,
)


# ── Core Metrics ───────────────────────────────────────────────────────────────

def daily_sharpe(daily_pnls: list[DailyPnL], annualize: bool = True) -> float:
    """
    Compute Sharpe ratio from daily PnL series.

    Includes zero-trade days (already filled by simulator).
    Annualizes by √252 unless disabled.
    """
    if len(daily_pnls) < 2:
        return 0.0

    pnls = [d.pnl for d in daily_pnls]
    mean_pnl = sum(pnls) / len(pnls)
    variance = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
    std_pnl = math.sqrt(variance) if variance > 0 else 0.0

    if std_pnl == 0:
        return 0.0

    sharpe = mean_pnl / std_pnl
    if annualize:
        sharpe *= math.sqrt(252)

    return sharpe


def profit_factor(trades: list[Trade]) -> float:
    """
    Gross profit / gross loss.

    > 1.0 means profitable. < 1.0 means losing.
    Returns inf if no losing trades (suspicious — usually means too few trades).
    """
    gross_profit = sum(t.net_pnl for t in trades if t.net_pnl > 0)
    gross_loss = sum(abs(t.net_pnl) for t in trades if t.net_pnl < 0)

    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def max_consecutive_losses(trades: list[Trade]) -> int:
    """Longest streak of losing trades."""
    max_streak = 0
    current_streak = 0

    for trade in trades:
        if trade.net_pnl < 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return max_streak


def win_rate(trades: list[Trade]) -> float:
    """Fraction of trades that are profitable."""
    if not trades:
        return 0.0
    winners = sum(1 for t in trades if t.net_pnl > 0)
    return winners / len(trades)


def avg_win_loss_ratio(trades: list[Trade]) -> float:
    """Average winning trade / average losing trade (absolute values)."""
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in trades if t.net_pnl < 0]

    if not wins or not losses:
        return 0.0

    avg_win = sum(wins) / len(wins)
    avg_loss = sum(losses) / len(losses)

    if avg_loss == 0:
        return float("inf")
    return avg_win / avg_loss


def max_drawdown_dollars(daily_pnls: list[DailyPnL]) -> float:
    """Maximum peak-to-trough drawdown in dollar terms."""
    if not daily_pnls:
        return 0.0

    equity = APEX_STARTING_EQUITY
    peak = equity
    max_dd = 0.0

    for d in daily_pnls:
        equity += d.pnl
        peak = max(peak, equity)
        dd = peak - equity
        max_dd = max(max_dd, dd)

    return max_dd


# ── Bootstrap Monte Carlo ─────────────────────────────────────────────────────

def bootstrap_p_pass(trades: list[Trade], n_sims: int = 10_000,
                     seed: Optional[int] = 42) -> float:
    """
    Estimate P(pass Apex challenge) via bootstrap Monte Carlo.

    Method:
      1. Extract net_pnl from each actual trade
      2. For each simulation:
         a. Resample trades with replacement (same number of trades)
         b. Walk through the resampled sequence tracking:
            - Cumulative equity
            - High-water mark
            - Trailing drawdown
         c. Challenge passes if equity reaches target WITHOUT trailing DD bust
      3. P(pass) = count(passes) / n_sims

    This is a bootstrap approach — we resample from the ACTUAL distribution
    of trade PnLs, not a parametric assumption. This preserves the real
    skewness, kurtosis, and tail risk of the strategy.
    """
    if not trades:
        return 0.0

    if seed is not None:
        random.seed(seed)

    trade_pnls = [t.net_pnl for t in trades]
    n_trades = len(trade_pnls)

    if n_trades == 0:
        return 0.0

    passes = 0

    for _ in range(n_sims):
        # Resample trades with replacement
        resampled = random.choices(trade_pnls, k=n_trades)

        equity = APEX_STARTING_EQUITY
        hwm = equity
        busted = False

        for pnl in resampled:
            equity += pnl
            hwm = max(hwm, equity)
            dd = hwm - equity

            if dd >= APEX_MAX_TRAILING_DRAWDOWN:
                busted = True
                break

        if not busted and (equity - APEX_STARTING_EQUITY) >= APEX_PROFIT_TARGET:
            passes += 1

    return passes / n_sims


def bootstrap_significance(trades: list[Trade], n_resamples: int = 10_000,
                           seed: Optional[int] = 42) -> float:
    """
    Test whether the strategy's mean PnL is significantly different from zero.

    Method: Bootstrap the mean PnL, compute how often the resampled mean
    is <= 0. This is the p-value.

    p < 0.05 → edge is likely real
    p > 0.05 → edge may be noise
    """
    if not trades:
        return 1.0  # no evidence of edge

    if seed is not None:
        random.seed(seed)

    trade_pnls = [t.net_pnl for t in trades]
    n = len(trade_pnls)
    observed_mean = sum(trade_pnls) / n

    if observed_mean <= 0:
        return 1.0  # strategy is losing — no edge to test

    count_below_zero = 0
    for _ in range(n_resamples):
        resampled = random.choices(trade_pnls, k=n)
        resampled_mean = sum(resampled) / n
        if resampled_mean <= 0:
            count_below_zero += 1

    return count_below_zero / n_resamples


def overfit_ratio(train_sharpe: float, test_sharpe: float) -> float:
    """
    Compute overfit ratio: test_sharpe / train_sharpe.

    Interpretation:
      > 0.8: Low overfitting (good)
      0.5 - 0.8: Moderate overfitting (caution)
      < 0.5: Severe overfitting (reject)

    Special cases:
      - If train_sharpe <= 0: return 0 (strategy doesn't even work in-sample)
      - If test_sharpe < 0: return 0 (out-of-sample is negative — terrible)
    """
    if train_sharpe <= 0:
        return 0.0
    if test_sharpe < 0:
        return 0.0
    return test_sharpe / train_sharpe


# ── Summary ────────────────────────────────────────────────────────────────────

def compute_all_metrics(result: BacktestResult,
                        train_sharpe: Optional[float] = None) -> dict:
    """
    Compute all metrics from a BacktestResult.

    Returns a dict with all metric values. Used by prepare.py to print
    the summary block.
    """
    ds = daily_sharpe(result.daily_pnls)
    pf = profit_factor(result.trades)
    wr = win_rate(result.trades)
    awl = avg_win_loss_ratio(result.trades)
    mcl = max_consecutive_losses(result.trades)
    mdd = max_drawdown_dollars(result.daily_pnls)
    p_pass = bootstrap_p_pass(result.trades)
    p_val = bootstrap_significance(result.trades)

    metrics = {
        "p_pass": p_pass,
        "test_sharpe": ds,
        "test_trades": len(result.trades),
        "profit_factor": pf,
        "win_rate": wr,
        "avg_win_loss_ratio": awl,
        "max_consecutive_losses": mcl,
        "max_drawdown": mdd,
        "p_value": p_val,
        "final_equity": result.final_equity,
        "total_commission": result.total_commission,
        "is_busted": result.is_busted,
        "total_bars": result.total_bars,
    }

    if train_sharpe is not None:
        metrics["overfit_ratio"] = overfit_ratio(train_sharpe, ds)

    return metrics
