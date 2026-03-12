"""Tests for budget.py — experiment budget enforcement."""

import pytest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from evaluation.budget import (
    _load_budget, _save_budget, check_budget, record_experiment,
    reset_budget, budget_status, DEFAULT_MAX_EXPERIMENTS,
    BUDGET_FILE, CACHE_DIR,
)


@pytest.fixture
def isolated_budget(tmp_path):
    """Redirect budget file to a temporary location."""
    budget_file = tmp_path / "experiment_budget.json"
    cache_dir = tmp_path
    with patch("evaluation.budget.BUDGET_FILE", budget_file), \
         patch("evaluation.budget.CACHE_DIR", cache_dir):
        yield budget_file


class TestLoadBudget:
    def test_no_file_returns_defaults(self, isolated_budget):
        data = _load_budget()
        assert data["cycle_id"] is None
        assert data["max_experiments"] == DEFAULT_MAX_EXPERIMENTS
        assert data["experiments"] == []

    def test_loads_existing(self, isolated_budget):
        isolated_budget.write_text(json.dumps({
            "cycle_id": "test-cycle",
            "max_experiments": 10,
            "experiments": [{"commit": "abc123"}],
        }))
        data = _load_budget()
        assert data["cycle_id"] == "test-cycle"
        assert len(data["experiments"]) == 1


class TestCheckBudget:
    def test_fresh_budget_not_exhausted(self, isolated_budget):
        remaining, exhausted = check_budget()
        assert remaining == DEFAULT_MAX_EXPERIMENTS
        assert exhausted is False

    def test_exhausted_after_max(self, isolated_budget):
        reset_budget("test", max_experiments=2)
        record_experiment("c1", "exp1")
        record_experiment("c2", "exp2")
        remaining, exhausted = check_budget()
        assert remaining == 0
        assert exhausted is True


class TestRecordExperiment:
    def test_increments_count(self, isolated_budget):
        reset_budget("test", max_experiments=10)
        record_experiment("abc123", "first exp")
        remaining, _ = check_budget()
        assert remaining == 9

    def test_records_commit_and_description(self, isolated_budget):
        reset_budget("test")
        record_experiment("abc123", "test description")
        data = _load_budget()
        assert data["experiments"][0]["commit"] == "abc123"
        assert data["experiments"][0]["description"] == "test description"
        assert "timestamp" in data["experiments"][0]


class TestResetBudget:
    def test_reset_clears_experiments(self, isolated_budget):
        record_experiment("old", "old")
        reset_budget("new-cycle", max_experiments=15)
        data = _load_budget()
        assert data["cycle_id"] == "new-cycle"
        assert data["max_experiments"] == 15
        assert data["experiments"] == []


class TestBudgetStatus:
    def test_status_format(self, isolated_budget):
        reset_budget("wf-mar12")
        status = budget_status()
        assert "wf-mar12" in status
        assert "0/" in status

    def test_status_after_experiments(self, isolated_budget):
        reset_budget("test", max_experiments=5)
        record_experiment("c1", "e1")
        record_experiment("c2", "e2")
        status = budget_status()
        assert "2/5" in status


class TestPersistence:
    def test_survives_reload(self, isolated_budget):
        """Budget state should persist across load/save cycles."""
        reset_budget("test", max_experiments=10)
        record_experiment("c1", "e1")
        # Re-load
        data = _load_budget()
        assert len(data["experiments"]) == 1
        assert data["cycle_id"] == "test"
