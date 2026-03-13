"""Per-strategy state manager for the live paper trader.

Each strategy gets its own StateManager with isolated:
  - AccountState (virtual $100K account)
  - Strategy instance state
  - Trade log (append-only JSONL)
  - Persistence to data_dir/state.json
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from engine.types import AccountState, Trade
from engine.account import create_initial_account, apply_fill, update_unrealized, reset_daily
from live.serialization import (
    account_to_dict, dict_to_account,
    strategy_to_dict, restore_strategy_state,
    trade_to_dict,
)

logger = logging.getLogger(__name__)


class StateManager:
    """Manages account state and persistence for a single strategy."""

    def __init__(self, data_dir: Path, strategy=None):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.strategy = strategy
        self.account: AccountState = create_initial_account()
        self.trades: list = []
        self.last_bar_time: str = ""
        self.status: str = "idle"

        # Load persisted state if it exists
        self._load()

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def trades_file(self) -> Path:
        return self.data_dir / "trades.jsonl"

    def apply_fill(self, fill) -> None:
        """Apply a fill to the account state."""
        self.account = apply_fill(self.account, fill)

    def update_unrealized(self, price: float) -> None:
        """Mark-to-market at current price."""
        self.account = update_unrealized(self.account, price)

    def reset_daily(self) -> None:
        """Reset daily counters."""
        self.account = reset_daily(self.account)

    def record_trade(self, trade) -> None:
        """Record a completed round-trip trade."""
        self.trades.append(trade)
        self._append_trade(trade)

    def get_snapshot(self) -> dict:
        """Return a JSON-safe snapshot of current state."""
        return {
            "account": account_to_dict(self.account),
            "strategy_state": strategy_to_dict(self.strategy) if self.strategy else {},
            "last_bar_time": self.last_bar_time,
            "status": self.status,
            "trade_count": len(self.trades),
        }

    def get_trades(self, limit: int = 50) -> list[dict]:
        """Return recent trades as dicts."""
        recent = self.trades[-limit:] if limit else self.trades
        result = []
        for t in recent:
            if isinstance(t, dict):
                result.append(t)
            else:
                result.append(trade_to_dict(t))
        return result

    def save(self) -> None:
        """Persist current state to disk."""
        snapshot = {
            "account": account_to_dict(self.account),
            "strategy_state": strategy_to_dict(self.strategy) if self.strategy else {},
            "last_bar_time": self.last_bar_time,
            "status": self.status,
            "saved_at": datetime.utcnow().isoformat(),
        }
        tmp = self.state_file.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(snapshot, f, indent=2)
        tmp.replace(self.state_file)
        logger.debug("State saved to %s", self.state_file)

    def _load(self) -> None:
        """Load persisted state from disk if available."""
        if not self.state_file.exists():
            return

        try:
            with open(self.state_file) as f:
                data = json.load(f)

            self.account = dict_to_account(data.get("account", {}))
            self.last_bar_time = data.get("last_bar_time", "")
            self.status = data.get("status", "idle")

            # Restore strategy state
            if self.strategy and "strategy_state" in data:
                restore_strategy_state(self.strategy, data["strategy_state"])

            logger.info("State loaded from %s", self.state_file)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load state from %s: %s", self.state_file, e)

        # Load trade log
        self._load_trades()

    def _load_trades(self) -> None:
        """Load trades from JSONL file."""
        if not self.trades_file.exists():
            return

        trades = []
        with open(self.trades_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        trades.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        self.trades = trades

    def _append_trade(self, trade) -> None:
        """Append a single trade to the JSONL log."""
        if isinstance(trade, dict):
            record = trade
        else:
            record = trade_to_dict(trade)

        with open(self.trades_file, "a") as f:
            f.write(json.dumps(record) + "\n")
