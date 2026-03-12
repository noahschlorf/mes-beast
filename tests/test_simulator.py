"""Tests for engine/simulator.py — import validation, force close, backtest loop."""

import pytest
import os
import tempfile
from datetime import datetime, time, timedelta

from engine.types import (
    Bar, Order, OrderSide, OrderType, FillReason, BacktestResult,
    APEX_STARTING_EQUITY,
)
from engine.simulator import (
    validate_strategy_imports, load_strategy, run_backtest,
    FORBIDDEN_MODULES, ALLOWED_MODULES,
)


# ── Import Validation ─────────────────────────────────────────────────────────

class TestValidateStrategyImports:
    def test_clean_strategy_passes(self, tmp_path):
        """Strategy using only allowed imports should pass."""
        code = '''
import math
from collections import deque
from datetime import time
from engine.types import Bar, Order, OrderSide, OrderType, AccountState

class Strategy:
    def on_bar(self, bar, account):
        return []
'''
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is True
        assert violations == []

    def test_forbidden_os_import_fails(self, tmp_path):
        code = "import os\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False
        assert any("os" in v for v in violations)

    def test_forbidden_pandas_fails(self, tmp_path):
        code = "import pandas as pd\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False

    def test_forbidden_requests_fails(self, tmp_path):
        code = "import requests\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False

    def test_forbidden_subprocess_fails(self, tmp_path):
        code = "import subprocess\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False

    def test_exec_call_rejected(self, tmp_path):
        code = "exec('print(1)')\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False
        assert any("exec" in v for v in violations)

    def test_eval_call_rejected(self, tmp_path):
        code = "x = eval('1+1')\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False

    def test_from_import_forbidden(self, tmp_path):
        code = "from pathlib import Path\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False

    def test_syntax_error_fails(self, tmp_path):
        code = "def foo(\nclass Strategy:\n    pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        valid, violations = validate_strategy_imports(str(path))
        assert valid is False
        assert any("SyntaxError" in v for v in violations)

    def test_allowed_modules_list(self):
        """Verify key allowed modules are in the whitelist."""
        for mod in ["math", "collections", "datetime", "engine.types"]:
            assert mod in ALLOWED_MODULES

    def test_forbidden_modules_list(self):
        """Verify dangerous modules are in the blacklist."""
        for mod in ["os", "subprocess", "requests", "pickle", "pandas"]:
            assert mod in FORBIDDEN_MODULES


# ── Strategy Loading ──────────────────────────────────────────────────────────

class TestLoadStrategy:
    def test_load_valid_strategy(self, tmp_path):
        code = '''
from engine.types import Bar, Order, AccountState

class Strategy:
    def __init__(self):
        self.count = 0
    def on_bar(self, bar, account):
        self.count += 1
        return []
'''
        path = tmp_path / "strategy.py"
        path.write_text(code)
        strategy = load_strategy(str(path))
        assert hasattr(strategy, "on_bar")
        assert strategy.count == 0

    def test_missing_strategy_class_raises(self, tmp_path):
        code = "def foo(): pass"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        with pytest.raises(ValueError, match="Strategy"):
            load_strategy(str(path))


# ── Backtest Loop ─────────────────────────────────────────────────────────────

class TestRunBacktest:
    @pytest.fixture
    def minimal_strategy(self, tmp_path):
        """A strategy that does nothing."""
        code = '''
from engine.types import Bar, Order, AccountState

class Strategy:
    def on_bar(self, bar, account):
        return []
'''
        path = tmp_path / "strategy.py"
        path.write_text(code)
        return str(path)

    def test_empty_bars(self, minimal_strategy):
        result = run_backtest([], minimal_strategy)
        assert isinstance(result, BacktestResult)
        assert result.total_bars == 0
        assert result.trades == []

    def test_returns_backtest_result(self, minimal_strategy, synthetic_day_bars):
        result = run_backtest(synthetic_day_bars, minimal_strategy)
        assert isinstance(result, BacktestResult)
        assert result.total_bars == len(synthetic_day_bars)
        assert result.final_equity == pytest.approx(APEX_STARTING_EQUITY)

    def test_no_trades_no_commission(self, minimal_strategy, synthetic_day_bars):
        result = run_backtest(synthetic_day_bars, minimal_strategy)
        assert result.total_commission == 0.0
        assert result.trades == []

    def test_daily_pnl_zero_days_filled(self, minimal_strategy, multi_day_bars):
        """Zero-trade days between trading days should be filled."""
        result = run_backtest(multi_day_bars, minimal_strategy)
        # Should have entries for weekend days between trading days
        assert len(result.daily_pnls) >= 3

    def test_force_close_at_1555(self, tmp_path, synthetic_day_bars):
        """Positions should be force-closed at 15:55 ET."""
        code = '''
from engine.types import Bar, Order, OrderSide, OrderType, AccountState

class Strategy:
    def __init__(self):
        self.entered = False
    def on_bar(self, bar, account):
        if not self.entered and bar.timestamp.hour == 10:
            self.entered = True
            return [Order(side=OrderSide.BUY, order_type=OrderType.MARKET,
                         quantity=1, tag="entry")]
        return []
'''
        path = tmp_path / "strategy.py"
        path.write_text(code)
        result = run_backtest(synthetic_day_bars, str(path))
        # Strategy enters once → force close at 15:55 → 1 round-trip
        assert len(result.trades) >= 1
        # Verify force close happened
        has_force_close = any(t.exit_tag == "force_close" for t in result.trades)
        assert has_force_close

    def test_import_validation_rejects_bad_strategy(self, tmp_path, synthetic_day_bars):
        code = "import os\nclass Strategy:\n    def on_bar(self, bar, account): return []"
        path = tmp_path / "strategy.py"
        path.write_text(code)
        with pytest.raises(ImportError):
            run_backtest(synthetic_day_bars, str(path))
