"""Flask web dashboard for the live paper trader.

Routes:
  GET /              — overview (strategy cards grid) or detail if single strategy
  GET /strategy/<id> — detail dashboard for a specific strategy
  GET /api/strategies — JSON list of strategy summaries
  GET /api/strategy/<id>/state — full JSON snapshot
  GET /api/strategy/<id>/trades — trades JSON
  GET /health        — aggregated health status (no auth required)
  GET /login         — login form (handled by auth module)
"""

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, abort

from live.auth import require_auth
from live.strategy_registry import StrategyRegistry


def create_app(registry: StrategyRegistry) -> Flask:
    """Create and configure the Flask app."""
    template_dir = Path(__file__).parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))

    # Install auth (no-op if DASHBOARD_TOKEN not set)
    require_auth(app)

    # ── Health endpoint (exempt from auth) ─────────────────────────────────

    @app.route("/health")
    def health():
        statuses = {}
        for slot in registry.all_slots():
            sm = slot.state_manager
            statuses[slot.id] = {
                "status": sm.status,
                "equity": sm.account.equity,
                "is_busted": sm.account.is_busted,
                "last_bar_time": sm.last_bar_time,
            }

        all_ok = all(not s["is_busted"] for s in statuses.values())
        return jsonify({
            "status": "ok" if all_ok else "degraded",
            "strategies": statuses,
        }), 200 if all_ok else 503

    # ── Overview / Index ───────────────────────────────────────────────────

    @app.route("/")
    def index():
        slots = registry.all_slots()

        # Single-strategy shortcut: render detail directly
        if len(slots) == 1:
            slot = slots[0]
            return _render_detail(slot, show_back=False)

        # Multi-strategy: render overview grid
        strategies = []
        for slot in slots:
            sm = slot.state_manager
            strategies.append({
                "id": slot.id,
                "name": slot.name,
                "status": sm.status,
                "equity": sm.account.equity,
                "day_pnl": sm.account.day_pnl,
                "position": sm.account.position.quantity,
                "trade_count": sm.account.total_trade_count,
            })

        return render_template("overview.html", strategies=strategies)

    # ── Strategy Detail ────────────────────────────────────────────────────

    @app.route("/strategy/<strategy_id>")
    def strategy_detail(strategy_id):
        slot = registry.get(strategy_id)
        if not slot:
            abort(404)
        return _render_detail(slot, show_back=(len(registry) > 1))

    def _render_detail(slot, show_back=True):
        sm = slot.state_manager
        return render_template(
            "dashboard.html",
            strategy_name=slot.name,
            strategy_id=slot.id,
            status=sm.status,
            account=sm.account,
            last_bar_time=sm.last_bar_time,
            trades=sm.get_trades(limit=50),
            show_back=show_back,
        )

    # ── API endpoints ──────────────────────────────────────────────────────

    @app.route("/api/strategies")
    def api_strategies():
        result = []
        for slot in registry.all_slots():
            sm = slot.state_manager
            result.append({
                "id": slot.id,
                "name": slot.name,
                "status": sm.status,
                "equity": sm.account.equity,
                "day_pnl": sm.account.day_pnl,
                "position": sm.account.position.quantity,
                "trade_count": sm.account.total_trade_count,
            })
        return jsonify(result)

    @app.route("/api/strategy/<strategy_id>/state")
    def api_strategy_state(strategy_id):
        slot = registry.get(strategy_id)
        if not slot:
            abort(404)
        return jsonify(slot.state_manager.get_snapshot())

    @app.route("/api/strategy/<strategy_id>/trades")
    def api_strategy_trades(strategy_id):
        slot = registry.get(strategy_id)
        if not slot:
            abort(404)
        return jsonify(slot.state_manager.get_trades(limit=100))

    return app
