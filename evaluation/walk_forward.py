#!/usr/bin/env python3
"""
Walk-forward out-of-sample evaluation for autoresearch-mes.

This is a SEPARATE evaluation pipeline from prepare.py. It does NOT modify
prepare.py or anything in engine/ or data/.

Purpose: Detect overfitting by testing the strategy across multiple
independent time windows instead of a single fixed test set.

Usage:
    python walk_forward.py --evaluate                    # Walk-forward, 1-month windows
    python walk_forward.py --evaluate --test-months 2    # 2-month windows
    python walk_forward.py --holdout                     # Final holdout (run ONCE)
    python walk_forward.py --evaluate --holdout          # Both
"""

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine.simulator import run_backtest, validate_strategy_imports
from engine.metrics import (
    daily_sharpe, bootstrap_p_pass, bootstrap_significance,
    compute_all_metrics, profit_factor, win_rate,
    max_consecutive_losses, avg_win_loss_ratio, max_drawdown_dollars,
)
from engine.types import Bar, DailyPnL, Trade
from data.splits import get_unique_dates
from evaluation.deflated_sharpe import deflated_sharpe_ratio
from evaluation.regime import tag_regime, regime_summary
from evaluation.budget import check_budget, record_experiment, budget_status

# ── Configuration ─────────────────────────────────────────────────────────────

CACHE_DIR = Path.home() / ".cache" / "autoresearch-mes"
STRATEGY_PATH = PROJECT_ROOT / "strategies" / "orb_breakout.py"

TRAIN_BARS_CACHE = CACHE_DIR / "train_bars.parquet"
TEST_BARS_CACHE = CACHE_DIR / "test_bars.parquet"
VAL_BARS_CACHE = CACHE_DIR / "val_bars.parquet"

DEFAULT_TEST_MONTHS = 1
DEFAULT_EMBARGO_DAYS = 1
MIN_TRAIN_MULTIPLIER = 2  # Train must be >= 2x test length in days


# ── Bar Loading ───────────────────────────────────────────────────────────────

def _load_bars(path: Path) -> list[Bar]:
    """Load bars from cached parquet file."""
    import pandas as pd

    if not path.exists():
        raise FileNotFoundError(
            f"Data not found at {path}. Run 'python prepare.py --download' first."
        )

    df = pd.read_parquet(path)
    bars = []
    for _, row in df.iterrows():
        ts = row["timestamp"]
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()
        if hasattr(ts, "tzinfo") and ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)

        bars.append(Bar(
            timestamp=ts,
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=int(row["volume"]),
            vwap=float(row["vwap"]),
            bar_count=int(row["bar_count"]),
        ))
    return bars


# ── Window Generation ─────────────────────────────────────────────────────────

def generate_windows(pool_bars: list[Bar], test_months: int = 1,
                     embargo_days: int = 1) -> list[dict]:
    """
    Generate anchored expanding walk-forward windows.

    Train always starts at the beginning of the pool. Each successive fold
    gets more training data, and the test window slides forward.

    Args:
        pool_bars: All bars available for walk-forward (excludes holdout)
        test_months: Length of each test window in approximate months
        embargo_days: Trading days gap between train end and test start

    Returns:
        List of dicts with fold info and test_bars for each window
    """
    dates = get_unique_dates(pool_bars)
    approx_test_days = test_months * 21  # ~21 trading days per month

    windows = []
    fold = 0

    # Minimum training = MIN_TRAIN_MULTIPLIER * test length
    min_train_days = approx_test_days * MIN_TRAIN_MULTIPLIER
    cursor = min_train_days

    while cursor + approx_test_days <= len(dates):
        fold += 1
        train_end_idx = cursor - embargo_days - 1
        test_start_idx = cursor
        test_end_idx = min(cursor + approx_test_days - 1, len(dates) - 1)

        if train_end_idx < 0:
            cursor += approx_test_days
            continue

        train_end_date = dates[train_end_idx]
        test_start_date = dates[test_start_idx]
        test_end_date = dates[test_end_idx]

        test_bars = [b for b in pool_bars
                     if test_start_date <= b.timestamp.date() <= test_end_date]

        if not test_bars:
            cursor += approx_test_days
            continue

        test_trading_days = len(set(b.timestamp.date() for b in test_bars))

        windows.append({
            "fold": fold,
            "train_end_date": train_end_date,
            "test_start_date": test_start_date,
            "test_end_date": test_end_date,
            "test_bars": test_bars,
            "test_trading_days": test_trading_days,
        })

        cursor += approx_test_days

    return windows


# ── Walk-Forward Evaluation ───────────────────────────────────────────────────

def evaluate_walk_forward(test_months: int = 1, embargo_days: int = 1,
                          strategy_id: str = None):
    """Run walk-forward evaluation across all OOS windows.

    Args:
        test_months: Length of each test window in approximate months
        embargo_days: Trading days gap between train end and test start
        strategy_id: Strategy ID from registry (e.g. 'STR-005'). If None, uses STRATEGY_PATH file.
    """
    # Resolve strategy
    if strategy_id:
        from strategies.registry import get_strategy, get_strategy_info
        strategy_obj = get_strategy(strategy_id)
        info = get_strategy_info(strategy_id)
        strategy_name = info.get("name", strategy_id)
    else:
        strategy_obj = None
        strategy_name = str(STRATEGY_PATH.name)

    print("=" * 60)
    print("WALK-FORWARD OUT-OF-SAMPLE EVALUATION")
    print(f"  Strategy: {strategy_name}")
    print("=" * 60)

    # Validate strategy imports (only for file-based strategies)
    if strategy_obj is None:
        print(f"\nValidating {STRATEGY_PATH}...")
        is_valid, violations = validate_strategy_imports(str(STRATEGY_PATH))
        if not is_valid:
            print("FAILED: Strategy import validation failed:")
            for v in violations:
                print(f"  x {v}")
            sys.exit(1)
        print("  OK Import validation passed")

    # Budget check
    remaining, exhausted = check_budget()
    print(f"\n  Budget: {budget_status()}")

    # Load walk-forward pool (train + test from prepare.py splits)
    print("\nLoading walk-forward data pool...")
    train_bars = _load_bars(TRAIN_BARS_CACHE)
    test_bars_orig = _load_bars(TEST_BARS_CACHE)
    pool_bars = train_bars + test_bars_orig
    pool_bars.sort(key=lambda b: b.timestamp)

    pool_dates = get_unique_dates(pool_bars)
    print(f"  Pool: {len(pool_bars)} bars, {len(pool_dates)} trading days")
    print(f"  Range: {pool_dates[0]} to {pool_dates[-1]}")

    # Generate windows
    windows = generate_windows(pool_bars, test_months, embargo_days)
    print(f"  Generated {len(windows)} walk-forward folds "
          f"({test_months}-month test, {embargo_days}-day embargo)")

    if not windows:
        print("\nERROR: No valid walk-forward windows. Need more data.")
        sys.exit(1)

    # Print window boundaries
    print("\n  Window boundaries:")
    for w in windows:
        print(f"    Fold {w['fold']}: Train ends {w['train_end_date']} | "
              f"Test {w['test_start_date']} to {w['test_end_date']} "
              f"({w['test_trading_days']}d)")

    # Run backtest on each window
    all_oos_trades: list[Trade] = []
    all_oos_daily_pnls: list[DailyPnL] = []
    window_results = []

    for w in windows:
        fold = w["fold"]
        print(f"\n--- Fold {fold}: {w['test_start_date']} to {w['test_end_date']} "
              f"({w['test_trading_days']}d) ---")

        t0 = time.time()
        if strategy_obj is not None:
            # Re-instantiate strategy each fold to reset state
            if strategy_id:
                from strategies.registry import get_strategy as _gs
                fold_strategy = _gs(strategy_id)
            else:
                fold_strategy = strategy_obj
            result = run_backtest(w["test_bars"], strategy=fold_strategy)
        else:
            result = run_backtest(w["test_bars"], str(STRATEGY_PATH),
                                  validate_imports=False)
        elapsed = time.time() - t0

        sharpe = daily_sharpe(result.daily_pnls)
        p_pass = bootstrap_p_pass(result.trades)
        p_val = bootstrap_significance(result.trades)
        pf = profit_factor(result.trades)
        wr = win_rate(result.trades)
        awl = avg_win_loss_ratio(result.trades)
        mcl = max_consecutive_losses(result.trades)
        mdd = max_drawdown_dollars(result.daily_pnls)
        regime = tag_regime(w["test_bars"])

        wr_dict = {
            "fold": fold,
            "test_start": str(w["test_start_date"]),
            "test_end": str(w["test_end_date"]),
            "test_days": w["test_trading_days"],
            "trades": len(result.trades),
            "sharpe": sharpe,
            "p_pass": p_pass,
            "p_value": p_val,
            "profit_factor": pf,
            "win_rate": wr,
            "avg_wl_ratio": awl,
            "max_consec_loss": mcl,
            "peak_drawdown": mdd,
            "final_equity": result.final_equity,
            "is_busted": result.is_busted,
            "regime": regime,
            "elapsed": elapsed,
        }
        window_results.append(wr_dict)

        all_oos_trades.extend(result.trades)
        all_oos_daily_pnls.extend(result.daily_pnls)

        print(f"  Sharpe: {sharpe:+.4f}  p_pass: {p_pass:.4f}  "
              f"trades: {len(result.trades)}  WR: {wr:.1%}  PF: {pf:.2f}  "
              f"DD: ${mdd:.0f}  regime: {regime}  ({elapsed:.1f}s)")

    # ── Aggregate metrics ──
    agg_sharpe = daily_sharpe(all_oos_daily_pnls)
    agg_p_pass = bootstrap_p_pass(all_oos_trades)
    agg_p_value = bootstrap_significance(all_oos_trades)
    agg_pf = profit_factor(all_oos_trades)
    agg_wr = win_rate(all_oos_trades)
    agg_awl = avg_win_loss_ratio(all_oos_trades)
    agg_mcl = max_consecutive_losses(all_oos_trades)
    agg_mdd = max_drawdown_dollars(all_oos_daily_pnls)

    per_window_sharpes = [w["sharpe"] for w in window_results]
    worst_window_sharpe = min(per_window_sharpes)
    positive_windows = sum(1 for s in per_window_sharpes if s > 0)
    consistency_ratio = positive_windows / len(per_window_sharpes)

    # Deflated Sharpe Ratio
    n_experiments = _count_experiments()
    daily_pnl_values = [d.pnl for d in all_oos_daily_pnls]
    dsr, dsr_pvalue = deflated_sharpe_ratio(
        observed_sharpe=agg_sharpe,
        daily_pnls=daily_pnl_values,
        n_experiments=max(1, n_experiments),
        n_days=len(all_oos_daily_pnls),
    )

    # ── Print aggregate summary ──
    print("\n" + "=" * 60)
    print("WALK-FORWARD AGGREGATE RESULTS")
    print("=" * 60)

    print(f"\n--- wf_agg ---")
    print(f"agg_sharpe:          {agg_sharpe:.4f}")
    print(f"agg_p_pass:          {agg_p_pass:.6f}")
    print(f"agg_p_value:         {agg_p_value:.6f}")
    print(f"agg_trades:          {len(all_oos_trades)}")
    print(f"agg_profit_factor:   {agg_pf:.4f}")
    print(f"agg_win_rate:        {agg_wr:.4f}")
    print(f"agg_wl_ratio:        {agg_awl:.4f}")
    print(f"agg_max_consec_loss: {agg_mcl}")
    print(f"agg_peak_drawdown:   {agg_mdd:.2f}")
    print(f"worst_window_sharpe: {worst_window_sharpe:.4f}")
    print(f"consistency_ratio:   {consistency_ratio:.4f}")
    print(f"deflated_sharpe:     {dsr:.6f}")
    print(f"dsr_pvalue:          {dsr_pvalue:.6f}")
    print(f"n_experiments:       {n_experiments}")
    print(f"n_folds:             {len(windows)}")
    print(f"--- end ---")

    # Per-window breakdown
    print(f"\n--- per_window ---")
    for w in window_results:
        status = "OK" if w["sharpe"] > 0 else "NEG"
        print(f"  fold_{w['fold']}: {w['test_start']} to {w['test_end']}  "
              f"sharpe={w['sharpe']:+.4f}  p_pass={w['p_pass']:.4f}  "
              f"trades={w['trades']:>3}  WR={w['win_rate']:.1%}  "
              f"regime={w['regime']:<4}  [{status}]")
    print(f"--- end ---")

    # ── Auto-assessment ──
    print(f"\n--- assessment ---")
    passes_all = True

    if len(all_oos_trades) < 30:
        print(f"  FAIL: agg_trades={len(all_oos_trades)} < 30")
        passes_all = False
    if all(w["is_busted"] for w in window_results):
        print(f"  FAIL: all windows busted")
        passes_all = False
    if dsr_pvalue > 0.50:
        print(f"  FAIL: dsr_pvalue={dsr_pvalue:.4f} > 0.50 (data-mining artifact)")
        passes_all = False
    if consistency_ratio < 0.5:
        print(f"  WARN: consistency={consistency_ratio:.2f} < 0.50 (less than half windows positive)")
        passes_all = False
    if worst_window_sharpe < -1.0:
        print(f"  WARN: worst_window_sharpe={worst_window_sharpe:.4f} < -1.0")
    if agg_p_value > 0.10:
        print(f"  WARN: agg_p_value={agg_p_value:.4f} > 0.10")
        passes_all = False
    if dsr_pvalue > 0.10:
        print(f"  WARN: dsr_pvalue={dsr_pvalue:.4f} > 0.10 (doesn't survive multiple testing)")
        passes_all = False

    if passes_all:
        print(f"  PASS: Strategy passes all walk-forward criteria")
    else:
        print(f"  OVERALL: Strategy does NOT pass walk-forward criteria")
    print(f"--- end ---")

    return {
        "agg_sharpe": agg_sharpe,
        "agg_p_pass": agg_p_pass,
        "agg_p_value": agg_p_value,
        "agg_trades": len(all_oos_trades),
        "consistency_ratio": consistency_ratio,
        "worst_window_sharpe": worst_window_sharpe,
        "dsr": dsr,
        "dsr_pvalue": dsr_pvalue,
        "passes_all": passes_all,
    }


# ── Holdout Evaluation ────────────────────────────────────────────────────────

def evaluate_holdout(strategy_id: str = None):
    """
    Run on final holdout set. Should only be called ONCE.
    Running this multiple times defeats its purpose.
    """
    # Resolve strategy
    if strategy_id:
        from strategies.registry import get_strategy
        strategy_obj = get_strategy(strategy_id)
    else:
        strategy_obj = None

    print("\n" + "=" * 60)
    print("FINAL HOLDOUT EVALUATION")
    print("=" * 60)
    print("\n  WARNING: This set should only be evaluated ONCE.")
    print("  Running it multiple times defeats its purpose.\n")

    # Validate (only for file-based strategies)
    if strategy_obj is None:
        is_valid, violations = validate_strategy_imports(str(STRATEGY_PATH))
        if not is_valid:
            print("FAILED: Strategy import validation failed.")
            sys.exit(1)

    val_bars = _load_bars(VAL_BARS_CACHE)
    val_dates = get_unique_dates(val_bars)
    print(f"  Holdout: {len(val_bars)} bars, {len(val_dates)} trading days")
    print(f"  Range: {val_dates[0]} to {val_dates[-1]}")

    t0 = time.time()
    if strategy_obj is not None:
        result = run_backtest(val_bars, strategy=strategy_obj)
    else:
        result = run_backtest(val_bars, str(STRATEGY_PATH), validate_imports=False)
    elapsed = time.time() - t0

    metrics = compute_all_metrics(result)
    regime = tag_regime(val_bars)

    print(f"\n--- holdout ---")
    print(f"holdout_sharpe:      {metrics['test_sharpe']:.4f}")
    print(f"holdout_p_pass:      {metrics['p_pass']:.6f}")
    print(f"holdout_p_value:     {metrics['p_value']:.6f}")
    print(f"holdout_trades:      {metrics['test_trades']}")
    print(f"holdout_win_rate:    {metrics['win_rate']:.4f}")
    print(f"holdout_pf:          {metrics['profit_factor']:.4f}")
    print(f"holdout_wl_ratio:    {metrics['avg_win_loss_ratio']:.4f}")
    print(f"holdout_drawdown:    {metrics['max_drawdown']:.2f}")
    print(f"holdout_equity:      {metrics['final_equity']:.2f}")
    print(f"holdout_busted:      {metrics['is_busted']}")
    print(f"holdout_regime:      {regime}")
    print(f"holdout_seconds:     {elapsed:.1f}")
    print(f"--- end ---")

    return metrics


# ── Helpers ───────────────────────────────────────────────────────────────────

def _count_experiments() -> int:
    """Count experiments from results.tsv (or results_wf.tsv)."""
    # Check walk-forward results first, fall back to original
    for tsv_name in ["results_wf.tsv", "results.tsv"]:
        tsv_path = PROJECT_ROOT / tsv_name
        if tsv_path.exists():
            with open(tsv_path) as f:
                lines = f.readlines()
            count = max(1, len(lines) - 1)  # subtract header
            return count
    return 1  # assume at least 1


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Walk-forward out-of-sample evaluation for autoresearch-mes"
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Run walk-forward evaluation across all OOS windows"
    )
    parser.add_argument(
        "--holdout", action="store_true",
        help="Run on final holdout set (should only be done ONCE)"
    )
    parser.add_argument(
        "--test-months", type=int, default=DEFAULT_TEST_MONTHS,
        help=f"Test window length in months (default: {DEFAULT_TEST_MONTHS})"
    )
    parser.add_argument(
        "--embargo-days", type=int, default=DEFAULT_EMBARGO_DAYS,
        help=f"Embargo gap in trading days (default: {DEFAULT_EMBARGO_DAYS})"
    )
    parser.add_argument(
        "--strategy", type=str, default=None,
        help="Strategy ID from registry (e.g. STR-005). If not set, uses orb_breakout.py file."
    )

    args = parser.parse_args()

    if not args.evaluate and not args.holdout:
        parser.print_help()
        sys.exit(1)

    if args.evaluate:
        evaluate_walk_forward(
            test_months=args.test_months,
            embargo_days=args.embargo_days,
            strategy_id=args.strategy,
        )

    if args.holdout:
        evaluate_holdout(strategy_id=args.strategy)


if __name__ == "__main__":
    main()
