"""Unified CLI entry point for mes-beast.

Usage:
    python cli.py list                          # List all strategies
    python cli.py info STR-006                  # Show strategy details
    python cli.py run STR-005 [--split test]    # Run single strategy backtest
    python cli.py compare [--split test]        # Compare all strategies
    python cli.py paper [--strategies STR-005,STR-006]  # Start paper trader
"""

import argparse
import sys
import json
from pathlib import Path


def cmd_list(args):
    """List all registered strategies."""
    from strategies.registry import list_strategies

    strategies = list_strategies()
    if not strategies:
        print("No strategies found in registry.json")
        return

    # Header
    print(f"\n{'ID':<10} {'Name':<45} {'Category':<18} {'Sharpe':>8} {'WR':>7} {'PF':>7} {'Trades':>7}")
    print("-" * 104)

    for s in strategies:
        sid = s.get("id", "?")
        name = s.get("name", "?")[:44]
        cat = s.get("category", "?")
        m = s.get("metrics", {})
        sharpe = f"{m['sharpe']:.2f}" if "sharpe" in m else "—"
        wr = f"{m['win_rate']:.1%}" if "win_rate" in m else "—"
        pf = f"{m['profit_factor']:.2f}" if "profit_factor" in m else "—"
        trades = str(m.get("trades", "—"))

        print(f"{sid:<10} {name:<45} {cat:<18} {sharpe:>8} {wr:>7} {pf:>7} {trades:>7}")

    print()


def cmd_info(args):
    """Show detailed info for a strategy."""
    from strategies.registry import get_strategy_info, SLUG_MAP

    info = get_strategy_info(args.strategy_id)
    if not info:
        print(f"Strategy '{args.strategy_id}' not found.")
        print(f"Available IDs: {', '.join(sorted(SLUG_MAP.keys()))}")
        return

    print(f"\n{'=' * 70}")
    print(f"  {info['id']}: {info['name']}")
    print(f"{'=' * 70}")
    print(f"\n  Category:    {info.get('category', '?')}")
    print(f"  Status:      {info.get('status', '?')}")
    print(f"  Source:      {info.get('source', '?')}")
    print(f"  File:        {info.get('file', '?')}")
    print(f"  Story:       {info.get('story', '?')}")
    print(f"  Composite:   {info.get('composite_score', '?')}")

    if info.get("hypothesis"):
        print(f"\n  Hypothesis:")
        # Word-wrap hypothesis at 65 chars
        words = info["hypothesis"].split()
        line = "    "
        for w in words:
            if len(line) + len(w) + 1 > 70:
                print(line)
                line = "    " + w
            else:
                line += " " + w if line.strip() else "    " + w
        if line.strip():
            print(line)

    m = info.get("metrics", {})
    if m:
        print(f"\n  Metrics:")
        print(f"    Trades:        {m.get('trades', '?')}")
        print(f"    Win Rate:      {m.get('win_rate', 0):.1%}")
        print(f"    Profit Factor: {m.get('profit_factor', 0):.2f}")
        print(f"    Sharpe:        {m.get('sharpe', 0):.4f}")
        print(f"    Max Drawdown:  ${m.get('max_drawdown', 0):,.2f}")
        print(f"    EV/Trade:      ${m.get('ev_per_trade', 0):,.2f}")
        print(f"    Total PnL:     ${m.get('total_pnl', 0):,.2f}")

    mc = info.get("mc_pass_rate")
    if mc is not None:
        print(f"\n  Monte Carlo:")
        print(f"    Pass Rate:     {mc:.1%}")
        print(f"    Method:        {info.get('mc_selection_method', '?')}")

    print()


def cmd_run(args):
    """Run a single strategy backtest."""
    from strategies.registry import get_strategy, get_strategy_info
    from engine.simulator import run_backtest
    from engine.metrics import compute_all_metrics

    strategy_id = args.strategy_id
    split = args.split

    print(f"\nLoading strategy {strategy_id}...")
    try:
        strategy = get_strategy(strategy_id)
    except ValueError as e:
        print(f"Error: {e}")
        return

    info = get_strategy_info(strategy_id)
    print(f"  -> {info.get('name', strategy_id)}")

    # Load bars
    bars = _load_bars(split)
    if bars is None:
        return

    print(f"Running backtest on {len(bars)} bars ({split} split)...")
    result = run_backtest(bars, strategy=strategy)

    metrics = compute_all_metrics(result)
    _print_metrics(strategy_id, metrics)


def cmd_compare(args):
    """Compare all strategies side by side."""
    from strategies.registry import get_strategy, list_strategies, STRATEGY_MAP
    from engine.simulator import run_backtest
    from engine.metrics import compute_all_metrics

    split = args.split

    bars = _load_bars(split)
    if bars is None:
        return

    results = {}
    for sid in sorted(STRATEGY_MAP.keys()):
        try:
            strategy = get_strategy(sid)
            print(f"Running {sid}...", end=" ", flush=True)
            result = run_backtest(bars, strategy=strategy)
            metrics = compute_all_metrics(result)
            results[sid] = metrics
            print(f"done ({metrics['test_trades']} trades, Sharpe={metrics['test_sharpe']:.2f})")
        except Exception as e:
            print(f"FAILED: {e}")
            results[sid] = None

    # Print comparison table
    print(f"\n{'ID':<10} {'Trades':>7} {'WR':>7} {'PF':>7} {'Sharpe':>8} {'MaxDD':>10} {'PnL':>12} {'p_pass':>8}")
    print("-" * 72)

    for sid in sorted(results.keys()):
        m = results[sid]
        if m is None:
            print(f"{sid:<10} {'FAILED':>7}")
            continue
        wr = f"{m['win_rate']:.1%}"
        pf = f"{m['profit_factor']:.2f}"
        sh = f"{m['test_sharpe']:.2f}"
        mdd = f"${m['max_drawdown']:,.0f}"
        pnl = f"${m['final_equity'] - 50000:,.0f}"
        pp = f"{m['p_pass']:.1%}"
        print(f"{sid:<10} {m['test_trades']:>7} {wr:>7} {pf:>7} {sh:>8} {mdd:>10} {pnl:>12} {pp:>8}")

    print()


def cmd_paper(args):
    """Start the paper trader."""
    strategy_ids = None
    if args.strategies:
        strategy_ids = [s.strip() for s in args.strategies.split(",")]

    try:
        from paper_trader.runner import run_scheduler, daily_job
    except ImportError as e:
        print(f"Error importing paper trader: {e}")
        print("Make sure all dependencies are installed: pip install schedule yfinance")
        return

    if args.once:
        print("Running single daily job...")
        daily_job(strategy_ids=strategy_ids)
    else:
        print("Starting paper trader scheduler...")
        if strategy_ids:
            print(f"  Strategies: {', '.join(strategy_ids)}")
        else:
            print("  Running all strategies")
        run_scheduler(strategy_ids=strategy_ids)


def _load_bars(split="test"):
    """Load bars for the requested split. Returns None on failure."""
    try:
        from data.polygon_client import PolygonClient
        from data.splits import temporal_split
    except ImportError as e:
        print(f"Import error: {e}")
        return None

    import os
    api_key = os.environ.get("POLYGON_API_KEY")
    if not api_key:
        print("Error: POLYGON_API_KEY environment variable not set.")
        print("  export POLYGON_API_KEY=your_key_here")
        print("  Get a free key at https://polygon.io")
        return None

    client = PolygonClient(api_key=api_key)

    print("Loading data from Polygon (or cache)...")
    try:
        bars = client.fetch_bars("2023-01-01", "2024-12-31")
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

    if not bars:
        print("No bars returned. Check your API key and date range.")
        return None

    splits = temporal_split(bars)

    if split == "train":
        return splits.train_bars
    elif split == "test":
        return splits.test_bars
    elif split == "val" or split == "validation":
        return splits.val_bars
    elif split == "all":
        return bars
    else:
        print(f"Unknown split: {split}. Use train/test/val/all.")
        return None


def _print_metrics(strategy_id, metrics):
    """Print metrics for a single strategy."""
    print(f"\n{'=' * 50}")
    print(f"  Results: {strategy_id}")
    print(f"{'=' * 50}")
    print(f"  Trades:           {metrics['test_trades']}")
    print(f"  Win Rate:         {metrics['win_rate']:.1%}")
    print(f"  Profit Factor:    {metrics['profit_factor']:.2f}")
    print(f"  Daily Sharpe:     {metrics['test_sharpe']:.4f}")
    print(f"  Max Drawdown:     ${metrics['max_drawdown']:,.2f}")
    print(f"  Final Equity:     ${metrics['final_equity']:,.2f}")
    print(f"  Total Commission: ${metrics['total_commission']:,.2f}")
    print(f"  P(pass Apex):     {metrics['p_pass']:.1%}")
    print(f"  P-value:          {metrics['p_value']:.4f}")
    busted = "YES" if metrics["is_busted"] else "No"
    print(f"  Busted:           {busted}")
    print()


def main():
    parser = argparse.ArgumentParser(
        prog="mes-beast",
        description="MES futures trading system — backtest, compare, and paper trade."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # list
    sp_list = subparsers.add_parser("list", help="List all strategies")
    sp_list.set_defaults(func=cmd_list)

    # info
    sp_info = subparsers.add_parser("info", help="Show strategy details")
    sp_info.add_argument("strategy_id", help="Strategy ID (e.g. STR-005) or slug (e.g. tod)")
    sp_info.set_defaults(func=cmd_info)

    # run
    sp_run = subparsers.add_parser("run", help="Run a single strategy backtest")
    sp_run.add_argument("strategy_id", help="Strategy ID or slug")
    sp_run.add_argument("--split", default="test", help="Data split: train/test/val/all (default: test)")
    sp_run.set_defaults(func=cmd_run)

    # compare
    sp_compare = subparsers.add_parser("compare", help="Compare all strategies")
    sp_compare.add_argument("--split", default="test", help="Data split (default: test)")
    sp_compare.set_defaults(func=cmd_compare)

    # paper
    sp_paper = subparsers.add_parser("paper", help="Start paper trader")
    sp_paper.add_argument("--strategies", default=None, help="Comma-separated strategy IDs (default: all)")
    sp_paper.add_argument("--once", action="store_true", help="Run once instead of scheduling")
    sp_paper.set_defaults(func=cmd_paper)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
