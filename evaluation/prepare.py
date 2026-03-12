#!/usr/bin/env python3
"""
Fixed evaluation pipeline for autoresearch-mes.

This file is READ-ONLY. The agent must NOT modify it.
It is the equivalent of prepare.py in Karpathy's autoresearch.

Usage:
    python prepare.py --download              # Fetch data from Polygon, cache, split
    python prepare.py --evaluate              # Run backtest on TEST split, print metrics
    python prepare.py --evaluate --train      # Also run on TRAIN split for overfit_ratio
    python prepare.py --download --evaluate   # Both

The --evaluate command:
  1. Loads cached data splits
  2. Validates strategy.py imports (AST check)
  3. Runs backtest on TEST split
  4. Computes all metrics (Sharpe, P(pass), significance, etc.)
  5. Prints a summary block in fixed format (parsed by the agent)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.polygon_client import PolygonClient, CACHE_DIR
from data.splits import temporal_split, get_unique_dates, SplitResult
from engine.simulator import run_backtest, validate_strategy_imports
from engine.metrics import (
    compute_all_metrics, daily_sharpe, bootstrap_p_pass,
    bootstrap_significance, overfit_ratio,
)
from engine.types import Bar


# ── Configuration ──────────────────────────────────────────────────────────────

# Date range for data download (2+ years of ES data)
DATA_START = "2022-01-03"
DATA_END = "2026-03-01"

# Walk-forward split ratios
TRAIN_FRAC = 0.6
TEST_FRAC = 0.2
VAL_FRAC = 0.2

# Paths
STRATEGY_PATH = PROJECT_ROOT / "strategy.py"
SPLITS_CACHE = CACHE_DIR / "splits.json"
TRAIN_BARS_CACHE = CACHE_DIR / "train_bars.parquet"
TEST_BARS_CACHE = CACHE_DIR / "test_bars.parquet"
VAL_BARS_CACHE = CACHE_DIR / "val_bars.parquet"


# ── Download ───────────────────────────────────────────────────────────────────

def download_data():
    """Fetch ES data from Polygon.io and create temporal splits."""
    print("=" * 60)
    print("DOWNLOADING ES 1-MINUTE DATA")
    print("=" * 60)

    client = PolygonClient()

    print(f"\nFetching {DATA_START} to {DATA_END}...")
    bars = client.fetch_bars(DATA_START, DATA_END, rth_only=True)

    if not bars:
        print("ERROR: No data fetched. Check your POLYGON_API_KEY.")
        sys.exit(1)

    print(f"\nTotal bars fetched: {len(bars)}")

    # Create temporal splits
    print(f"\nCreating {TRAIN_FRAC:.0%}/{TEST_FRAC:.0%}/{VAL_FRAC:.0%} temporal split...")
    split = temporal_split(bars, TRAIN_FRAC, TEST_FRAC, VAL_FRAC)

    # Cache splits as parquet for fast loading
    _save_bars(split.train_bars, TRAIN_BARS_CACHE)
    _save_bars(split.test_bars, TEST_BARS_CACHE)
    _save_bars(split.val_bars, VAL_BARS_CACHE)

    # Save split metadata (with exact day counts, not bar//390 approximation)
    meta = {
        "data_start": DATA_START,
        "data_end": DATA_END,
        "total_bars": len(bars),
        "train_bars": len(split.train_bars),
        "test_bars": len(split.test_bars),
        "val_bars": len(split.val_bars),
        "train_days": len(get_unique_dates(split.train_bars)),
        "test_days": len(get_unique_dates(split.test_bars)),
        "val_days": len(get_unique_dates(split.val_bars)),
        "train_start": str(split.train_start),
        "train_end": str(split.train_end),
        "test_start": str(split.test_start),
        "test_end": str(split.test_end),
        "val_start": str(split.val_start),
        "val_end": str(split.val_end),
    }
    with open(SPLITS_CACHE, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nData cached to {CACHE_DIR}")
    print("Download complete.")


def _save_bars(bars: list[Bar], path: Path):
    """Save bars to parquet for fast reloading."""
    import pandas as pd

    records = []
    for b in bars:
        records.append({
            "timestamp": b.timestamp,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
            "vwap": b.vwap,
            "bar_count": b.bar_count,
        })

    df = pd.DataFrame(records)
    df.to_parquet(path, index=False)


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
        if hasattr(ts, 'to_pydatetime'):
            ts = ts.to_pydatetime()
        # Strip timezone if present
        if hasattr(ts, 'tzinfo') and ts.tzinfo is not None:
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


# ── Evaluate ───────────────────────────────────────────────────────────────────

def evaluate(include_train: bool = False):
    """
    Run backtest on TEST split and print metrics summary.

    If include_train=True, also runs on TRAIN split to compute overfit_ratio.
    """
    print("=" * 60)
    print("EVALUATING STRATEGY")
    print("=" * 60)

    # ── Validate strategy imports ──
    print(f"\nValidating {STRATEGY_PATH}...")
    is_valid, violations = validate_strategy_imports(str(STRATEGY_PATH))
    if not is_valid:
        print("FAILED: Strategy import validation failed:")
        for v in violations:
            print(f"  ✗ {v}")
        sys.exit(1)
    print("  ✓ Import validation passed")

    # ── Load test data ──
    print("\nLoading test data...")
    test_bars = _load_bars(TEST_BARS_CACHE)
    print(f"  {len(test_bars)} test bars loaded")

    # ── Load split metadata ──
    with open(SPLITS_CACHE) as f:
        meta = json.load(f)

    # ── Run backtest on TEST split ──
    print("\nRunning backtest on TEST split...")
    t0 = time.time()
    test_result = run_backtest(test_bars, str(STRATEGY_PATH))
    test_time = time.time() - t0
    print(f"  Completed in {test_time:.1f}s")

    # ── Optionally run on TRAIN split for overfit ratio ──
    train_sharpe_val = None
    if include_train:
        print("\nRunning backtest on TRAIN split...")
        train_bars = _load_bars(TRAIN_BARS_CACHE)
        t0 = time.time()
        train_result = run_backtest(train_bars, str(STRATEGY_PATH),
                                    validate_imports=False)
        train_time = time.time() - t0
        print(f"  Completed in {train_time:.1f}s ({len(train_bars)} bars)")

        from engine.metrics import daily_sharpe as ds_func
        train_sharpe_val = ds_func(train_result.daily_pnls)
        print(f"  Train Sharpe: {train_sharpe_val:.4f}")

    # ── Compute metrics ──
    print("\nComputing metrics...")
    metrics = compute_all_metrics(test_result, train_sharpe=train_sharpe_val)

    # ── Compute additional context ──
    # Use exact day counts if available, fall back to bar//390 for old caches
    training_days = int(meta.get("train_days", int(meta["train_bars"]) // 390))
    test_days = int(meta.get("test_days", int(meta["test_bars"]) // 390))

    # ── Print summary ──
    print("\n---")
    print(f"p_pass:           {metrics['p_pass']:.6f}")
    print(f"test_sharpe:      {metrics['test_sharpe']:.4f}")
    print(f"test_trades:      {metrics['test_trades']}")
    if "overfit_ratio" in metrics:
        print(f"overfit_ratio:    {metrics['overfit_ratio']:.4f}")
    else:
        print(f"overfit_ratio:    N/A (run with --train)")
    print(f"p_value:          {metrics['p_value']:.6f}")
    print(f"peak_drawdown:    {metrics['max_drawdown']:.2f}")
    print(f"profit_factor:    {metrics['profit_factor']:.4f}")
    print(f"win_rate:         {metrics['win_rate']:.4f}")
    print(f"avg_wl_ratio:     {metrics['avg_win_loss_ratio']:.4f}")
    print(f"max_consec_loss:  {metrics['max_consecutive_losses']}")
    print(f"total_commission: {metrics['total_commission']:.2f}")
    print(f"final_equity:     {metrics['final_equity']:.2f}")
    print(f"is_busted:        {metrics['is_busted']}")
    print(f"training_days:    {training_days}")
    print(f"test_days:        {test_days}")
    print(f"backtest_seconds: {test_time:.1f}")
    print("---")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="autoresearch-mes: data download and evaluation pipeline"
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Download ES data from Polygon.io and create temporal splits"
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Run backtest on TEST split and print metrics"
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Also run on TRAIN split (for overfit_ratio calculation)"
    )

    args = parser.parse_args()

    if not args.download and not args.evaluate:
        parser.print_help()
        sys.exit(1)

    if args.download:
        download_data()

    if args.evaluate:
        evaluate(include_train=args.train)


if __name__ == "__main__":
    main()
