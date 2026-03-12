"""Statistics computation for the paper trader."""

import math
import random
from typing import Optional


def compute_running_stats(trades: list[dict], strategy_id: Optional[str] = None) -> dict:
    """Compute running statistics from paper trade log entries.

    Args:
        trades: list of trade dicts with 'pnl_dol', 'pnl_pts', 'outcome' keys
        strategy_id: if provided, label in the stats dict

    Returns:
        dict with win_rate, profit_factor, sharpe, total_pnl, etc.
    """
    if not trades:
        return {
            "strategy": strategy_id or "all",
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_pnl": 0.0,
            "avg_pnl": 0.0,
            "max_win": 0.0,
            "max_loss": 0.0,
            "sharpe": 0.0,
            "consecutive_losses": 0,
        }

    pnls = [t['pnl_dol'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_pnl = sum(pnls)
    gross_wins = sum(wins) if wins else 0.0
    gross_losses = abs(sum(losses)) if losses else 0.0

    # Profit factor
    pf = gross_wins / gross_losses if gross_losses > 0 else (
        float("inf") if gross_wins > 0 else 0.0
    )

    # Sharpe (daily-ish, not annualized since these are trade-level)
    mean_pnl = total_pnl / len(pnls)
    if len(pnls) > 1:
        variance = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
        std_pnl = math.sqrt(variance) if variance > 0 else 0.0
        sharpe = mean_pnl / std_pnl if std_pnl > 0 else 0.0
    else:
        sharpe = 0.0

    # Max consecutive losses
    max_consec = 0
    current_consec = 0
    for p in pnls:
        if p <= 0:
            current_consec += 1
            max_consec = max(max_consec, current_consec)
        else:
            current_consec = 0

    return {
        "strategy": strategy_id or "all",
        "total_trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "profit_factor": pf,
        "total_pnl": total_pnl,
        "avg_pnl": mean_pnl,
        "max_win": max(pnls) if pnls else 0.0,
        "max_loss": min(pnls) if pnls else 0.0,
        "sharpe": sharpe,
        "consecutive_losses": max_consec,
    }


def monte_carlo(trades: list[dict], n_sims: int = 5000,
                target_profit: float = 3000.0,
                max_drawdown: float = 2500.0) -> dict:
    """Run Monte Carlo simulation on trade PnLs.

    Resamples trade sequence and checks pass/bust rates.

    Returns:
        dict with pass_rate, bust_rate, median_final, percentiles
    """
    if not trades:
        return {"pass_rate": 0.0, "bust_rate": 1.0, "median_final": 0.0}

    pnls = [t['pnl_dol'] for t in trades]
    n_trades = len(pnls)

    pass_count = 0
    bust_count = 0
    finals = []

    for _ in range(n_sims):
        equity = 0.0
        peak = 0.0
        busted = False

        sim_pnls = random.choices(pnls, k=n_trades)
        for p in sim_pnls:
            equity += p
            peak = max(peak, equity)
            dd = peak - equity
            if dd >= max_drawdown:
                busted = True
                break

        if busted:
            bust_count += 1
        elif equity >= target_profit:
            pass_count += 1

        finals.append(equity)

    finals.sort()
    return {
        "pass_rate": pass_count / n_sims,
        "bust_rate": bust_count / n_sims,
        "median_final": finals[len(finals) // 2] if finals else 0.0,
        "p10": finals[int(n_sims * 0.1)] if finals else 0.0,
        "p90": finals[int(n_sims * 0.9)] if finals else 0.0,
    }


def format_daily_report(all_trades: list[dict], strategy_ids: list[str],
                        target_date: str) -> str:
    """Format a daily report string, with per-strategy and aggregate stats.

    Args:
        all_trades: all trades for the day (already filtered by date)
        strategy_ids: list of strategy IDs that ran
        target_date: date string for the header

    Returns:
        formatted report string
    """
    lines = [f"=== Paper Trading Report: {target_date} ===\n"]

    # Per-strategy stats
    for sid in strategy_ids:
        strat_trades = [t for t in all_trades if t.get('strategy') == sid]
        stats = compute_running_stats(strat_trades, strategy_id=sid)
        lines.append(f"\n--- {sid} ---")
        lines.append(f"  Trades: {stats['total_trades']}")
        if stats['total_trades'] > 0:
            lines.append(f"  PnL:    ${stats['total_pnl']:+,.2f}")
            lines.append(f"  WR:     {stats['win_rate']:.1%}")
        else:
            lines.append("  No trades today")

    # Aggregate
    agg = compute_running_stats(all_trades, strategy_id="AGGREGATE")
    lines.append(f"\n--- AGGREGATE ---")
    lines.append(f"  Total Trades: {agg['total_trades']}")
    lines.append(f"  Total PnL:    ${agg['total_pnl']:+,.2f}")
    if agg['total_trades'] > 0:
        lines.append(f"  Win Rate:     {agg['win_rate']:.1%}")
        lines.append(f"  PF:           {agg['profit_factor']:.2f}")
        lines.append(f"  Avg PnL:      ${agg['avg_pnl']:+,.2f}")

    return "\n".join(lines)
