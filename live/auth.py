"""Authentication for the live paper trading dashboard.

Single-token auth via DASHBOARD_TOKEN env var. Supports:
  - Login form at /login (sets session cookie)
  - Query param ?token=<value> (for API/bookmark access)
  - /health exempt (Railway healthcheck)
  - No auth when DASHBOARD_TOKEN not set (local dev)
"""

import os
import secrets

from flask import (
    Flask, request, session, redirect, url_for,
    render_template,
)


def require_auth(app: Flask) -> None:
    """Install authentication on a Flask app.

    Reads DASHBOARD_TOKEN from env. If not set, auth is disabled
    (backward compatible for local dev).
    """
    token = os.environ.get("DASHBOARD_TOKEN")

    if not token:
        # No token configured — skip auth entirely
        return

    # Derive secret key from the token for session signing
    app.secret_key = secrets.token_hex(32)

    EXEMPT_PREFIXES = ("/health", "/login", "/static")

    @app.before_request
    def _check_auth():
        # Exempt paths
        for prefix in EXEMPT_PREFIXES:
            if request.path.startswith(prefix):
                return None

        # Check query param
        query_token = request.args.get("token")
        if query_token and secrets.compare_digest(query_token, token):
            session["authenticated"] = True
            return None

        # Check session cookie
        if session.get("authenticated"):
            return None

        # Not authenticated — redirect to login
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            submitted = request.form.get("token", "")
            if secrets.compare_digest(submitted, token):
                session["authenticated"] = True
                return redirect(url_for("index"))
            else:
                return render_template("login.html", error="Invalid token"), 401

        return render_template("login.html", error=None)
