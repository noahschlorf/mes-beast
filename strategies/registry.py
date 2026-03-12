"""Strategy registry — maps strategy IDs to their implementations."""

import json
from pathlib import Path

# Lazy imports to avoid circular dependencies
STRATEGY_MAP = {
    "STR-000": ("strategies.orb_breakout", "Strategy"),
    "STR-001": ("strategies.or_pullback", "ORPullback"),
    "STR-002": ("strategies.vwap_reversion", "VWAPReversion"),
    "STR-003": ("strategies.failed_breakout", "FailedBreakoutFade"),
    "STR-004": ("strategies.momentum_breakout", "MomentumBreakout"),
    "STR-005": ("strategies.tod_volatility", "TimeOfDayVolatility"),
    "STR-006": ("strategies.composite_edge", "CompositeEdge"),
}

# Slug aliases
SLUG_MAP = {
    "orb": "STR-000",
    "orb_breakout": "STR-000",
    "or_pullback": "STR-001",
    "vwap_reversion": "STR-002",
    "vwap": "STR-002",
    "failed_breakout": "STR-003",
    "momentum_breakout": "STR-004",
    "momentum": "STR-004",
    "tod_volatility": "STR-005",
    "tod": "STR-005",
    "composite_edge": "STR-006",
    "composite": "STR-006",
}


def get_strategy(strategy_id: str):
    """Instantiate a strategy by ID (e.g. 'STR-005') or slug (e.g. 'tod')."""
    # Resolve slug to ID
    resolved = SLUG_MAP.get(strategy_id, strategy_id)

    if resolved not in STRATEGY_MAP:
        available = list(STRATEGY_MAP.keys()) + list(SLUG_MAP.keys())
        raise ValueError(f"Unknown strategy: {strategy_id}. Available: {sorted(set(available))}")

    module_path, class_name = STRATEGY_MAP[resolved]

    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls()


def list_strategies() -> list[dict]:
    """Return metadata for all registered strategies."""
    registry_path = Path(__file__).parent / "registry.json"
    if registry_path.exists():
        with open(registry_path) as f:
            data = json.load(f)
        return data.get("strategies", [])
    return []


def get_strategy_info(strategy_id: str) -> dict:
    """Get detailed info for a strategy from registry.json."""
    resolved = SLUG_MAP.get(strategy_id, strategy_id)
    for s in list_strategies():
        if s["id"] == resolved:
            return s
    return {}
