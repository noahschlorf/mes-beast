"""Telegram bot command handlers for the paper trader.

Supports:
    /status [strategy_id]  — stats for one or all strategies
    /trades [strategy_id]  — recent trades
    /verdict [strategy_id] — edge assessment
    /compare               — side-by-side strategy comparison
"""

from typing import Optional

from paper_trader.trade_log import load_all_trades
from paper_trader.stats import compute_running_stats, monte_carlo


def handle_status(strategy_id: Optional[str] = None) -> str:
    """Generate status report for one or all strategies.

    Args:
        strategy_id: optional strategy filter (e.g. 'STR-005')

    Returns:
        formatted status string
    """
    trades = load_all_trades(strategy_id)
    stats = compute_running_stats(trades, strategy_id=strategy_id or "all")

    if stats["total_trades"] == 0:
        label = strategy_id or "all strategies"
        return f"No trades recorded for {label}."

    label = strategy_id or "All Strategies"
    lines = [
        f"<b>Status: {label}</b>",
        f"",
        f"Trades:     {stats['total_trades']}",
        f"Win Rate:   {stats['win_rate']:.1%}",
        f"PF:         {stats['profit_factor']:.2f}",
        f"Total PnL:  ${stats['total_pnl']:+,.2f}",
        f"Avg PnL:    ${stats['avg_pnl']:+,.2f}",
        f"Sharpe:     {stats['sharpe']:.2f}",
        f"Max Win:    ${stats['max_win']:+,.2f}",
        f"Max Loss:   ${stats['max_loss']:+,.2f}",
        f"Max Consec Losses: {stats['consecutive_losses']}",
    ]
    return "\n".join(lines)


def handle_trades(strategy_id: Optional[str] = None, limit: int = 10) -> str:
    """Show recent trades for one or all strategies.

    Args:
        strategy_id: optional strategy filter
        limit: max trades to show (default 10)

    Returns:
        formatted trades string
    """
    trades = load_all_trades(strategy_id)

    if not trades:
        label = strategy_id or "all strategies"
        return f"No trades recorded for {label}."

    recent = trades[-limit:]
    label = strategy_id or "All"

    lines = [f"<b>Recent Trades ({label})</b>", ""]
    for t in recent:
        sid = t.get('strategy', '?')
        date = t.get('date', '?')
        direction = t.get('direction', '?')
        pnl = t['pnl_dol']
        outcome = t.get('outcome', '?')
        emoji = "W" if pnl > 0 else "L"
        lines.append(f"  [{sid}] {date} {direction} {emoji} ${pnl:+,.2f} ({outcome})")

    return "\n".join(lines)


def handle_verdict(strategy_id: Optional[str] = None) -> str:
    """Assess whether the strategy has a tradable edge.

    Uses Monte Carlo simulation to estimate pass/bust probability.

    Args:
        strategy_id: optional strategy filter

    Returns:
        formatted verdict string
    """
    trades = load_all_trades(strategy_id)
    label = strategy_id or "All Strategies"

    if len(trades) < 10:
        return f"Need at least 10 trades for {label} to assess edge. Currently: {len(trades)}."

    stats = compute_running_stats(trades, strategy_id=strategy_id)
    mc = monte_carlo(trades)

    # Verdict logic
    if mc["pass_rate"] >= 0.6 and stats["sharpe"] > 0.5:
        verdict = "TRADABLE EDGE — proceed with caution"
    elif mc["pass_rate"] >= 0.3:
        verdict = "MARGINAL — needs more data or refinement"
    else:
        verdict = "NO EDGE — do not trade live"

    lines = [
        f"<b>Verdict: {label}</b>",
        "",
        f"Trades:     {stats['total_trades']}",
        f"Win Rate:   {stats['win_rate']:.1%}",
        f"Sharpe:     {stats['sharpe']:.2f}",
        "",
        f"Monte Carlo ({5000} sims):",
        f"  Pass Rate:  {mc['pass_rate']:.1%}",
        f"  Bust Rate:  {mc['bust_rate']:.1%}",
        f"  Median PnL: ${mc['median_final']:+,.2f}",
        f"  P10:        ${mc['p10']:+,.2f}",
        f"  P90:        ${mc['p90']:+,.2f}",
        "",
        f"Verdict: {verdict}",
    ]
    return "\n".join(lines)


def handle_compare() -> str:
    """Compare all strategies side by side.

    Returns:
        formatted comparison string
    """
    all_trades = load_all_trades()
    if not all_trades:
        return "No trades recorded yet."

    # Get unique strategy IDs
    strategy_ids = sorted(set(t.get('strategy', '?') for t in all_trades))

    lines = [
        "<b>Strategy Comparison</b>",
        "",
        f"{'ID':<10} {'Trades':>7} {'WR':>7} {'PF':>7} {'PnL':>10}",
        "-" * 43,
    ]

    for sid in strategy_ids:
        strat_trades = [t for t in all_trades if t.get('strategy') == sid]
        stats = compute_running_stats(strat_trades, strategy_id=sid)
        wr = f"{stats['win_rate']:.1%}"
        pf = f"{stats['profit_factor']:.2f}"
        pnl = f"${stats['total_pnl']:+,.0f}"
        lines.append(f"{sid:<10} {stats['total_trades']:>7} {wr:>7} {pf:>7} {pnl:>10}")

    # Aggregate
    agg = compute_running_stats(all_trades)
    lines.append("-" * 43)
    wr = f"{agg['win_rate']:.1%}"
    pf = f"{agg['profit_factor']:.2f}"
    pnl = f"${agg['total_pnl']:+,.0f}"
    lines.append(f"{'TOTAL':<10} {agg['total_trades']:>7} {wr:>7} {pf:>7} {pnl:>10}")

    return "\n".join(lines)


def dispatch_command(command: str, args: list[str]) -> str:
    """Dispatch a telegram command to the appropriate handler.

    Args:
        command: command name without slash (e.g. 'status')
        args: list of arguments

    Returns:
        response string
    """
    strategy_id = args[0] if args else None

    if command == "status":
        return handle_status(strategy_id)
    elif command == "trades":
        return handle_trades(strategy_id)
    elif command == "verdict":
        return handle_verdict(strategy_id)
    elif command == "compare":
        return handle_compare()
    else:
        return (
            "Available commands:\n"
            "  /status [strategy_id]\n"
            "  /trades [strategy_id]\n"
            "  /verdict [strategy_id]\n"
            "  /compare"
        )
