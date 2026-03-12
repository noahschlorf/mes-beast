"""Notification system for paper trader — Telegram and Discord."""

import os
import json
import requests
from typing import Optional


# ── Telegram ──────────────────────────────────────────────────────────────────

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


def send_telegram(message: str, parse_mode: str = "HTML") -> bool:
    """Send a message via Telegram bot.

    Requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID env vars.

    Returns:
        True if sent successfully, False otherwise.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": parse_mode,
    }

    try:
        resp = requests.post(url, json=payload, timeout=10)
        return resp.status_code == 200
    except requests.RequestException:
        return False


# ── Discord ───────────────────────────────────────────────────────────────────

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")


def send_discord(message: str) -> bool:
    """Send a message via Discord webhook.

    Requires DISCORD_WEBHOOK_URL env var.

    Returns:
        True if sent successfully, False otherwise.
    """
    if not DISCORD_WEBHOOK_URL:
        return False

    payload = {"content": message}

    try:
        resp = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=10)
        return resp.status_code in (200, 204)
    except requests.RequestException:
        return False


# ── Unified sender ────────────────────────────────────────────────────────────

def send_notification(message: str, channels: Optional[list[str]] = None) -> dict:
    """Send notification to all configured channels.

    Args:
        message: text to send
        channels: list of channel names to use. Default: all configured.
                  Options: 'telegram', 'discord'

    Returns:
        dict mapping channel name to success boolean
    """
    if channels is None:
        channels = ["telegram", "discord"]

    results = {}
    for ch in channels:
        if ch == "telegram":
            results["telegram"] = send_telegram(message)
        elif ch == "discord":
            results["discord"] = send_discord(message)
    return results
