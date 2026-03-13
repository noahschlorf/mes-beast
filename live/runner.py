"""Main entry point for the live paper trading system.

Starts the polling loop in a background thread and serves the Flask dashboard.
"""

import argparse
import logging
import os
import signal
import sys
from pathlib import Path
from threading import Event, Thread

from live.strategy_loader import load_strategies
from live.poller import polling_loop
from live.web import create_app

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="MES live paper trader")
    parser.add_argument("--config", default="strategies.toml",
                        help="Path to strategies.toml (default: strategies.toml)")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"),
                        help="Data directory for state persistence (default: data/)")
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT", "8080")),
                        help="HTTP port (default: 8080)")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--no-poll", action="store_true",
                        help="Disable polling (dashboard only)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable Flask debug mode")
    args = parser.parse_args()

    # Logging
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(args.data_dir) / "app.log", mode="a"),
        ],
    )

    config_path = Path(args.config)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Load strategies
    logger.info("Loading strategies from %s", config_path)
    registry = load_strategies(config_path, data_dir)
    logger.info("Loaded %d strategies: %s", len(registry), registry.all_ids())

    # Shutdown coordination
    stop_event = Event()

    def _shutdown(signum, frame):
        logger.info("Shutdown signal received, saving state...")
        stop_event.set()
        for slot in registry.all_slots():
            slot.state_manager.save()
        logger.info("State saved. Exiting.")
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Start polling thread
    poll_thread = None
    if not args.no_poll:
        poll_thread = Thread(
            target=polling_loop,
            args=(registry, stop_event),
            daemon=True,
            name="poller",
        )
        poll_thread.start()
        logger.info("Polling thread started")

    # Start Flask
    app = create_app(registry)
    logger.info("Starting dashboard on %s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
