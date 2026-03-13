"""Tests for the authentication module."""

import os
import pytest
from unittest.mock import patch

from flask import Flask

from live.auth import require_auth
from live.strategy_registry import StrategyRegistry
from live.web import create_app


@pytest.fixture
def empty_registry():
    """A registry with no strategies (for auth-only testing)."""
    return StrategyRegistry()


@pytest.fixture
def app_no_token(empty_registry):
    """App with no DASHBOARD_TOKEN set."""
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("DASHBOARD_TOKEN", None)
        app = create_app(empty_registry)
        app.config["TESTING"] = True
        return app


@pytest.fixture
def app_with_token(empty_registry):
    """App with DASHBOARD_TOKEN set."""
    with patch.dict(os.environ, {"DASHBOARD_TOKEN": "test-secret-123"}):
        app = create_app(empty_registry)
        app.config["TESTING"] = True
        yield app


class TestAuthDisabled:
    """When DASHBOARD_TOKEN is not set, everything is open."""

    def test_health_open(self, app_no_token):
        with app_no_token.test_client() as c:
            resp = c.get("/health")
            assert resp.status_code == 200

    def test_index_open(self, app_no_token):
        with app_no_token.test_client() as c:
            resp = c.get("/")
            # With empty registry it may 200 or render empty, but not redirect
            assert resp.status_code == 200


class TestAuthEnabled:
    """When DASHBOARD_TOKEN is set, auth is enforced."""

    def test_health_exempt(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.get("/health")
            assert resp.status_code == 200

    def test_index_redirects_to_login(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.get("/")
            assert resp.status_code == 302
            assert "/login" in resp.headers["Location"]

    def test_login_page_renders(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.get("/login")
            assert resp.status_code == 200
            assert b"Dashboard Token" in resp.data

    def test_login_wrong_token(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.post("/login", data={"token": "wrong"})
            assert resp.status_code == 401
            assert b"Invalid token" in resp.data

    def test_login_correct_token(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.post("/login", data={"token": "test-secret-123"},
                          follow_redirects=False)
            assert resp.status_code == 302
            assert resp.headers["Location"] == "/"

    def test_login_sets_session(self, app_with_token):
        with app_with_token.test_client() as c:
            c.post("/login", data={"token": "test-secret-123"})
            # Subsequent request should work
            resp = c.get("/")
            assert resp.status_code == 200

    def test_query_param_grants_access(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.get("/?token=test-secret-123")
            assert resp.status_code == 200

    def test_query_param_wrong_token(self, app_with_token):
        with app_with_token.test_client() as c:
            resp = c.get("/?token=wrong")
            assert resp.status_code == 302
            assert "/login" in resp.headers["Location"]
