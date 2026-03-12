"""
Classify market regime for walk-forward test windows.

Each test period is tagged as bull/bear/chop based on the
underlying price movement relative to a random walk expectation.
"""

import math
from engine.types import Bar


def _compute_regime_stats(bars: list[Bar]) -> dict:
    """
    Compute core regime statistics from a bar series.

    Returns dict with daily_closes, cum_return, daily_vol, ann_vol,
    n_days, expected_range, and regime tag. Returns None-like defaults
    if insufficient data.
    """
    daily_closes: dict = {}
    for b in bars:
        daily_closes[b.timestamp.date()] = b.close

    sorted_dates = sorted(daily_closes.keys())
    closes = [daily_closes[d] for d in sorted_dates]

    if len(closes) < 2:
        return {
            "regime": "chop",
            "cum_return": 0.0,
            "daily_vol": 0.0,
            "ann_vol": 0.0,
            "n_days": len(sorted_dates),
        }

    cum_return = (closes[-1] / closes[0]) - 1.0

    daily_returns = []
    for i in range(1, len(closes)):
        daily_returns.append((closes[i] / closes[i - 1]) - 1.0)

    if not daily_returns:
        return {
            "regime": "chop",
            "cum_return": cum_return,
            "daily_vol": 0.0,
            "ann_vol": 0.0,
            "n_days": len(sorted_dates),
        }

    mean_ret = sum(daily_returns) / len(daily_returns)
    var_ret = sum((r - mean_ret) ** 2 for r in daily_returns) / max(1, len(daily_returns) - 1)
    daily_vol = math.sqrt(var_ret)
    ann_vol = daily_vol * math.sqrt(252)

    n_days = len(daily_returns)
    expected_range = daily_vol * math.sqrt(n_days)

    if expected_range == 0 or len(sorted_dates) < 3:
        regime = "chop"
    elif cum_return > expected_range:
        regime = "bull"
    elif cum_return < -expected_range:
        regime = "bear"
    else:
        regime = "chop"

    return {
        "regime": regime,
        "cum_return": cum_return,
        "daily_vol": daily_vol,
        "ann_vol": ann_vol,
        "n_days": len(sorted_dates),
    }


def tag_regime(bars: list[Bar]) -> str:
    """
    Classify a period's market regime.

    Method:
    1. Compute cumulative return over the period
    2. Compute realized daily volatility
    3. Compute expected random walk range: vol * sqrt(T)
    4. If return > expected range: "bull"
       If return < -expected range: "bear"
       Otherwise: "chop"

    Args:
        bars: List of bars for the test period
    Returns:
        One of "bull", "bear", "chop"
    """
    return _compute_regime_stats(bars)["regime"]


def regime_summary(bars: list[Bar]) -> dict:
    """
    Extended regime information for a period.
    Returns dict with regime, cumulative return, and volatility.
    """
    stats = _compute_regime_stats(bars)
    return {
        "regime": stats["regime"],
        "cumulative_return_pct": stats["cum_return"] * 100,
        "annualized_vol_pct": stats["ann_vol"] * 100,
        "trading_days": stats["n_days"],
    }
