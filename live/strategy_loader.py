"""Load strategies from a TOML config file into a StrategyRegistry.

Handles:
  - Parsing strategies.toml (tomllib on 3.11+, tomli fallback)
  - Creating isolated StateManager per strategy
  - Backward compatibility: falls back to loading from strategies/registry.py
  - Migration: moves old /data/state.json to /data/strategies/default/
"""

import logging
import shutil
from pathlib import Path

from strategies.registry import get_strategy
from live.state_manager import StateManager
from live.strategy_registry import StrategyRegistry, StrategySlot

logger = logging.getLogger(__name__)


def _load_toml(path: Path) -> dict:
    """Load a TOML file, using tomllib (3.11+) or tomli fallback."""
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            raise ImportError(
                "TOML support requires Python 3.11+ or 'tomli' package. "
                "Install with: pip install tomli"
            )

    with open(path, "rb") as f:
        return tomllib.load(f)


def _migrate_old_state(data_dir: Path, default_id: str) -> None:
    """Migrate old flat state.json to the new per-strategy layout."""
    old_state = data_dir / "state.json"
    new_dir = data_dir / "strategies" / default_id

    if old_state.exists() and not new_dir.exists():
        logger.info("Migrating old state.json to %s", new_dir)
        new_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old_state), str(new_dir / "state.json"))

        old_trades = data_dir / "trades.jsonl"
        if old_trades.exists():
            shutil.move(str(old_trades), str(new_dir / "trades.jsonl"))


def load_strategies(config_path: Path, data_dir: Path) -> StrategyRegistry:
    """Load strategies from a TOML config into a StrategyRegistry.

    Each strategy entry in the TOML gets:
      - A strategy instance (loaded via strategies.registry)
      - An isolated StateManager with its own data directory

    Args:
        config_path: Path to strategies.toml
        data_dir: Base data directory (e.g., /data on Railway)

    Returns:
        StrategyRegistry with all configured strategies
    """
    registry = StrategyRegistry()
    strategies_data_dir = data_dir / "strategies"

    if config_path.exists():
        config = _load_toml(config_path)
        entries = config.get("strategy", [])

        for entry in entries:
            sid = entry["id"]
            enabled = entry.get("enabled", True)

            if not enabled:
                logger.info("Strategy %s is disabled, skipping", sid)
                continue

            # Load the strategy — supports registry ID (STR-xxx), slug, or path
            strategy_ref = entry.get("ref", entry.get("path", sid))

            try:
                strategy = get_strategy(strategy_ref)
            except (ValueError, ImportError) as e:
                logger.error("Failed to load strategy %s (ref=%s): %s", sid, strategy_ref, e)
                continue

            # Create isolated state manager
            slot_data_dir = strategies_data_dir / sid
            state_manager = StateManager(slot_data_dir, strategy=strategy)

            slot = StrategySlot(
                id=sid,
                strategy=strategy,
                state_manager=state_manager,
                enabled=enabled,
                label=entry.get("label", ""),
            )
            registry.register(slot)
            logger.info("Loaded strategy: %s (%s)", sid, slot.name)

    if len(registry) == 0:
        # Fallback: load default ORB strategy
        logger.info("No config found or empty — loading default ORB strategy")
        default_id = "default"

        _migrate_old_state(data_dir, default_id)

        try:
            strategy = get_strategy("STR-000")
        except Exception:
            strategy = get_strategy("orb")

        slot_data_dir = strategies_data_dir / default_id
        state_manager = StateManager(slot_data_dir, strategy=strategy)

        slot = StrategySlot(
            id=default_id,
            strategy=strategy,
            state_manager=state_manager,
            label="ORB Breakout (Default)",
        )
        registry.register(slot)

    return registry
