"""Tests for the strategy loader."""

import json
import pytest
from pathlib import Path

from live.strategy_loader import load_strategies


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def config_file(tmp_path):
    """Create a strategies.toml config file."""
    config = tmp_path / "strategies.toml"
    config.write_text(
        '[[strategy]]\n'
        'id = "orb_v1"\n'
        'ref = "STR-000"\n'
        'label = "ORB Breakout v1"\n'
        'enabled = true\n'
    )
    return config


class TestLoadStrategies:
    def test_loads_from_toml(self, config_file, data_dir):
        registry = load_strategies(config_file, data_dir)
        assert len(registry) == 1
        assert "orb_v1" in registry

        slot = registry.get("orb_v1")
        assert slot.name == "ORB Breakout v1"
        assert slot.enabled is True
        assert slot.state_manager is not None

    def test_creates_isolated_data_dirs(self, config_file, data_dir):
        registry = load_strategies(config_file, data_dir)
        slot = registry.get("orb_v1")
        assert slot.state_manager.data_dir == data_dir / "strategies" / "orb_v1"
        assert slot.state_manager.data_dir.exists()

    def test_disabled_strategy_skipped(self, tmp_path, data_dir):
        """Disabled strategies are skipped; fallback loads default if none remain."""
        config = tmp_path / "strategies.toml"
        config.write_text(
            '[[strategy]]\n'
            'id = "disabled_one"\n'
            'ref = "STR-000"\n'
            'enabled = false\n'
        )
        registry = load_strategies(config, data_dir)
        # All disabled → fallback loads "default"
        assert len(registry) == 1
        assert "default" in registry
        assert "disabled_one" not in registry

    def test_fallback_when_no_config(self, tmp_path, data_dir):
        missing_config = tmp_path / "nonexistent.toml"
        registry = load_strategies(missing_config, data_dir)
        assert len(registry) == 1
        assert "default" in registry

    def test_multiple_strategies(self, tmp_path, data_dir):
        config = tmp_path / "strategies.toml"
        config.write_text(
            '[[strategy]]\n'
            'id = "orb_v1"\n'
            'ref = "STR-000"\n'
            'enabled = true\n'
            '\n'
            '[[strategy]]\n'
            'id = "vwap_v1"\n'
            'ref = "STR-002"\n'
            'label = "VWAP Reversion"\n'
            'enabled = true\n'
        )
        registry = load_strategies(config, data_dir)
        assert len(registry) == 2
        assert "orb_v1" in registry
        assert "vwap_v1" in registry

    def test_migration_old_state(self, tmp_path, data_dir):
        """Old flat state.json should be migrated to strategies/default/."""
        data_dir.mkdir(parents=True, exist_ok=True)

        # Create old-style flat state
        old_state = data_dir / "state.json"
        old_state.write_text('{"account": {"equity": 99500}}')

        old_trades = data_dir / "trades.jsonl"
        old_trades.write_text('{"net_pnl": -500}\n')

        missing_config = tmp_path / "nonexistent.toml"
        registry = load_strategies(missing_config, data_dir)

        # Old files should have been moved
        assert not old_state.exists()
        assert not old_trades.exists()

        # New location should exist
        new_dir = data_dir / "strategies" / "default"
        assert (new_dir / "state.json").exists()
        assert (new_dir / "trades.jsonl").exists()

    def test_each_strategy_gets_fresh_account(self, config_file, data_dir):
        """Each strategy should start with an independent $100K account."""
        registry = load_strategies(config_file, data_dir)
        slot = registry.get("orb_v1")
        assert slot.state_manager.account.equity == 100_000.0
