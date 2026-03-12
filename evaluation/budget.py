#!/usr/bin/env python3
"""
Experiment budget enforcement for walk-forward optimization cycles.

Prevents the classic mistake: running 200+ experiments against a test set
until one looks good by chance.

Budget state is stored in ~/.cache/autoresearch-mes/experiment_budget.json.

Usage as CLI:
    python budget.py --reset <cycle_id> [--max 20]    # Start fresh cycle
    python budget.py --status                          # Show current budget
"""

import argparse
import fcntl
import json
from datetime import datetime
from pathlib import Path

CACHE_DIR = Path.home() / ".cache" / "autoresearch-mes"
BUDGET_FILE = CACHE_DIR / "experiment_budget.json"
DEFAULT_MAX_EXPERIMENTS = 20


def _load_budget() -> dict:
    """Load budget file, or return default."""
    if BUDGET_FILE.exists():
        with open(BUDGET_FILE) as f:
            return json.load(f)
    return {
        "cycle_id": None,
        "max_experiments": DEFAULT_MAX_EXPERIMENTS,
        "experiments": [],
    }


def _save_budget(data: dict):
    """Save budget to file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(BUDGET_FILE, "w") as f:
        json.dump(data, f, indent=2)


def check_budget() -> tuple[int, bool]:
    """
    Check remaining experiment budget.

    Returns:
        (remaining_count, is_exhausted)
    """
    data = _load_budget()
    used = len(data["experiments"])
    max_exp = data["max_experiments"]
    remaining = max(0, max_exp - used)
    return remaining, remaining == 0


def record_experiment(commit: str = "", description: str = ""):
    """Record that an experiment was run. File-locked for concurrent safety."""
    lock_path = BUDGET_FILE.with_suffix(".lock")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            data = _load_budget()
            data["experiments"].append({
                "commit": commit,
                "timestamp": datetime.now().isoformat(),
                "description": description,
            })
            _save_budget(data)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def reset_budget(cycle_id: str, max_experiments: int = DEFAULT_MAX_EXPERIMENTS):
    """Start a new optimization cycle with fresh budget."""
    data = {
        "cycle_id": cycle_id,
        "max_experiments": max_experiments,
        "experiments": [],
    }
    _save_budget(data)
    print(f"Budget reset: cycle '{cycle_id}', max {max_experiments} experiments")


def budget_status() -> str:
    """Return human-readable budget status."""
    data = _load_budget()
    used = len(data["experiments"])
    max_exp = data["max_experiments"]
    cycle = data.get("cycle_id", "unknown")
    return f"Cycle '{cycle}': {used}/{max_exp} experiments used ({max_exp - used} remaining)"


def main():
    parser = argparse.ArgumentParser(description="Experiment budget management")
    parser.add_argument("--reset", metavar="CYCLE_ID",
                        help="Reset budget with a new cycle ID")
    parser.add_argument("--max", type=int, default=DEFAULT_MAX_EXPERIMENTS,
                        help=f"Max experiments per cycle (default: {DEFAULT_MAX_EXPERIMENTS})")
    parser.add_argument("--status", action="store_true",
                        help="Show current budget status")

    args = parser.parse_args()

    if args.reset:
        reset_budget(args.reset, args.max)
    elif args.status:
        print(budget_status())
    else:
        print(budget_status())


if __name__ == "__main__":
    main()
