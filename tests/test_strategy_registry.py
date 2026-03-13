"""Tests for the strategy registry."""

import pytest
from pathlib import Path
from unittest.mock import MagicMock

from live.strategy_registry import StrategyRegistry, StrategySlot
from live.state_manager import StateManager


@pytest.fixture
def mock_strategy():
    s = MagicMock()
    s.name = "Test Strategy"
    return s


@pytest.fixture
def tmp_state_manager(tmp_path, mock_strategy):
    return StateManager(tmp_path / "test_slot", strategy=mock_strategy)


class TestStrategySlot:
    def test_name_from_label(self, mock_strategy, tmp_state_manager):
        slot = StrategySlot(
            id="test",
            strategy=mock_strategy,
            state_manager=tmp_state_manager,
            label="My Custom Label",
        )
        assert slot.name == "My Custom Label"

    def test_name_from_strategy(self, mock_strategy, tmp_state_manager):
        slot = StrategySlot(
            id="test",
            strategy=mock_strategy,
            state_manager=tmp_state_manager,
        )
        assert slot.name == "Test Strategy"

    def test_name_fallback_to_id(self, tmp_state_manager):
        strategy = MagicMock()
        strategy.name = ""
        slot = StrategySlot(
            id="fallback_id",
            strategy=strategy,
            state_manager=tmp_state_manager,
        )
        assert slot.name == "fallback_id"


class TestStrategyRegistry:
    def test_register_and_get(self, mock_strategy, tmp_state_manager):
        registry = StrategyRegistry()
        slot = StrategySlot(id="s1", strategy=mock_strategy,
                            state_manager=tmp_state_manager)
        registry.register(slot)

        assert registry.get("s1") is slot
        assert registry.get("nonexistent") is None

    def test_all_slots_returns_enabled_only(self, mock_strategy, tmp_path):
        registry = StrategyRegistry()

        sm1 = StateManager(tmp_path / "s1", strategy=mock_strategy)
        sm2 = StateManager(tmp_path / "s2", strategy=mock_strategy)

        slot1 = StrategySlot(id="s1", strategy=mock_strategy,
                             state_manager=sm1, enabled=True)
        slot2 = StrategySlot(id="s2", strategy=mock_strategy,
                             state_manager=sm2, enabled=False)

        registry.register(slot1)
        registry.register(slot2)

        active = registry.all_slots()
        assert len(active) == 1
        assert active[0].id == "s1"

    def test_len(self, mock_strategy, tmp_state_manager):
        registry = StrategyRegistry()
        assert len(registry) == 0

        slot = StrategySlot(id="s1", strategy=mock_strategy,
                            state_manager=tmp_state_manager)
        registry.register(slot)
        assert len(registry) == 1

    def test_contains(self, mock_strategy, tmp_state_manager):
        registry = StrategyRegistry()
        slot = StrategySlot(id="s1", strategy=mock_strategy,
                            state_manager=tmp_state_manager)
        registry.register(slot)

        assert "s1" in registry
        assert "s2" not in registry

    def test_all_ids(self, mock_strategy, tmp_state_manager):
        registry = StrategyRegistry()
        slot = StrategySlot(id="s1", strategy=mock_strategy,
                            state_manager=tmp_state_manager)
        registry.register(slot)

        assert registry.all_ids() == ["s1"]
