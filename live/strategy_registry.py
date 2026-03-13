"""Strategy registry for the live paper trader.

Holds StrategySlot instances, each with an isolated strategy + StateManager.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from live.state_manager import StateManager


@dataclass
class StrategySlot:
    """A single strategy slot with its own isolated state."""
    id: str
    strategy: object
    state_manager: StateManager
    enabled: bool = True
    label: str = ""

    @property
    def name(self) -> str:
        """Display name: label, or strategy class name, or id."""
        if self.label:
            return self.label
        if hasattr(self.strategy, "name") and self.strategy.name:
            return self.strategy.name
        return self.id


class StrategyRegistry:
    """Registry of strategy slots for multi-strategy live trading."""

    def __init__(self):
        self._slots: dict[str, StrategySlot] = {}

    def register(self, slot: StrategySlot) -> None:
        """Register a strategy slot."""
        self._slots[slot.id] = slot

    def get(self, strategy_id: str) -> Optional[StrategySlot]:
        """Get a slot by strategy ID."""
        return self._slots.get(strategy_id)

    def all_slots(self) -> list[StrategySlot]:
        """Return all registered slots (enabled only)."""
        return [s for s in self._slots.values() if s.enabled]

    def all_ids(self) -> list[str]:
        """Return all registered strategy IDs."""
        return list(self._slots.keys())

    def __len__(self) -> int:
        return len(self._slots)

    def __contains__(self, strategy_id: str) -> bool:
        return strategy_id in self._slots
