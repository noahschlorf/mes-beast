"""Polygon.io REST client for fetching and caching ES futures 1-minute bars.

Fetches continuous front-month ES data, caches locally as parquet files,
and converts to Bar NamedTuples for the backtesting engine.

Usage:
    client = PolygonClient(api_key="your_key")
    bars = client.fetch_bars("2023-01-01", "2024-12-31")

Environment variable: POLYGON_API_KEY
"""

import os
import time as time_module
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import pytz
import requests

from engine.types import Bar


# ── Configuration ──────────────────────────────────────────────────────────────

CACHE_DIR = Path.home() / ".cache" / "autoresearch-mes"
# SPY is used as proxy for ES/MES futures (Basic Polygon plan doesn't include futures)
# SPY tracks the same S&P 500 index and trades during the same RTH hours.
# We multiply SPY prices by 10 to approximate ES/MES price levels (~$570 SPY → ~$5700 ES).
TICKER = "SPY"
SPY_TO_ES_MULTIPLIER = 10.0  # SPY ~$570 → ES ~$5700
TIMESPAN = "minute"
MULTIPLIER = 1
ET_TZ = pytz.timezone("US/Eastern")

# RTH (Regular Trading Hours) for ES
RTH_START = (9, 30)   # 9:30 AM ET
RTH_END = (16, 0)     # 4:00 PM ET

# Polygon API limits
MAX_RESULTS_PER_REQUEST = 50_000
REQUEST_DELAY_SECONDS = 0.25  # basic plan rate limiting


class PolygonClient:
    """Fetch and cache 1-minute ES bars from Polygon.io."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Polygon API key required. Set POLYGON_API_KEY environment "
                "variable or pass api_key parameter."
            )
        self.base_url = "https://api.polygon.io"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def fetch_bars(self, start_date: str, end_date: str,
                   rth_only: bool = True) -> list[Bar]:
        """
        Fetch 1-minute bars for the date range.

        Checks cache first, fetches from API only for missing months.
        Returns list of Bar objects sorted chronologically.

        Args:
            start_date: "YYYY-MM-DD" format
            end_date: "YYYY-MM-DD" format
            rth_only: if True, filter to Regular Trading Hours (9:30-16:00 ET)
        """
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        end = datetime.strptime(end_date, "%Y-%m-%d").date()

        # Generate list of months to fetch
        months = _get_months(start, end)
        all_dfs = []

        for year, month in months:
            cache_path = self._cache_path(year, month)

            if cache_path.exists():
                print(f"  Cache hit: {year}-{month:02d}")
                df = pd.read_parquet(cache_path)
            else:
                print(f"  Fetching: {year}-{month:02d} from Polygon.io...")
                df = self._fetch_month(year, month)
                if len(df) > 0:
                    df.to_parquet(cache_path, index=False)
                    print(f"    → Cached {len(df)} bars")
                else:
                    print(f"    → No data for {year}-{month:02d}")
                    continue

            all_dfs.append(df)

        if not all_dfs:
            print("WARNING: No data fetched!")
            return []

        combined = pd.concat(all_dfs, ignore_index=True)
        combined = combined.sort_values("timestamp").reset_index(drop=True)

        # Filter to requested date range
        combined = combined[
            (combined["date"] >= start) &
            (combined["date"] <= end)
        ]

        # Filter to RTH if requested
        if rth_only:
            combined = _filter_rth(combined)

        # Convert to Bar objects
        bars = _df_to_bars(combined)
        print(f"  Total: {len(bars)} bars ({start_date} to {end_date})")
        return bars

    def _fetch_month(self, year: int, month: int) -> pd.DataFrame:
        """Fetch one month of 1-minute data from Polygon API."""
        # Calculate month boundaries
        month_start = date(year, month, 1)
        if month == 12:
            month_end = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = date(year, month + 1, 1) - timedelta(days=1)

        all_results = []
        from_date = month_start.strftime("%Y-%m-%d")
        to_date = month_end.strftime("%Y-%m-%d")

        url = (
            f"{self.base_url}/v2/aggs/ticker/{TICKER}"
            f"/range/{MULTIPLIER}/{TIMESPAN}/{from_date}/{to_date}"
        )
        params = {
            "adjusted": "true",
            "sort": "asc",
            "limit": MAX_RESULTS_PER_REQUEST,
            "apiKey": self.api_key,
        }

        while True:
            time_module.sleep(REQUEST_DELAY_SECONDS)
            response = requests.get(url, params=params)

            if response.status_code == 429:
                # Rate limited — wait and retry
                print("    Rate limited, waiting 12s...")
                time_module.sleep(12)
                continue

            if response.status_code != 200:
                print(f"    API error {response.status_code}: {response.text[:200]}")
                break

            data = response.json()
            results = data.get("results", [])

            if not results:
                break

            all_results.extend(results)

            # Check for pagination
            next_url = data.get("next_url")
            if next_url:
                url = next_url
                params = {"apiKey": self.api_key}
            else:
                break

        if not all_results:
            return pd.DataFrame()

        df = pd.DataFrame(all_results)
        df = _process_raw_df(df)
        return df

    def _cache_path(self, year: int, month: int) -> Path:
        """Path to cached parquet file for a given month."""
        return CACHE_DIR / f"es_1min_{year}_{month:02d}.parquet"


# ── Data Processing ────────────────────────────────────────────────────────────

def _process_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw Polygon API response to clean DataFrame."""
    # Polygon returns timestamps in milliseconds
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(ET_TZ)

    # Rename columns to standard names
    df = df.rename(columns={
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "v": "volume",
        "vw": "vwap",
        "n": "bar_count",
    })

    # Add date column for filtering
    df["date"] = df["timestamp"].dt.date

    # Select and order columns
    cols = ["timestamp", "date", "open", "high", "low", "close",
            "volume", "vwap", "bar_count"]
    available = [c for c in cols if c in df.columns]

    # Fill missing optional columns
    if "vwap" not in df.columns:
        df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    if "bar_count" not in df.columns:
        df["bar_count"] = 0

    df = df[cols].copy()

    # Clean data
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0).astype(int)
    df["bar_count"] = df["bar_count"].fillna(0).astype(int)

    # Convert SPY prices to ES-equivalent price levels
    # SPY ~$570 → ES ~$5700 (multiply by 10)
    # This makes the price levels, tick sizes, and dollar impacts
    # approximate real MES/ES trading
    for col in ["open", "high", "low", "close", "vwap"]:
        df[col] = df[col] * SPY_TO_ES_MULTIPLIER

    # Round prices to MES tick size (0.25)
    for col in ["open", "high", "low", "close", "vwap"]:
        df[col] = (df[col] / 0.25).round() * 0.25

    return df


def _filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to Regular Trading Hours (9:30 AM - 4:00 PM ET)."""
    times = df["timestamp"].dt.time
    rth_start = pd.Timestamp("09:30").time()
    rth_end = pd.Timestamp("16:00").time()
    mask = (times >= rth_start) & (times < rth_end)
    return df[mask].reset_index(drop=True)


def _df_to_bars(df: pd.DataFrame) -> list[Bar]:
    """Convert DataFrame rows to list of Bar NamedTuples."""
    bars = []
    for _, row in df.iterrows():
        ts = row["timestamp"]
        # Convert to naive datetime (engine doesn't need timezone)
        if hasattr(ts, "tzinfo") and ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)

        bars.append(Bar(
            timestamp=ts.to_pydatetime() if hasattr(ts, 'to_pydatetime') else ts,
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=int(row["volume"]),
            vwap=float(row["vwap"]),
            bar_count=int(row["bar_count"]),
        ))
    return bars


def _get_months(start: date, end: date) -> list[tuple[int, int]]:
    """Generate list of (year, month) tuples between start and end dates."""
    months = []
    current = date(start.year, start.month, 1)
    end_month = date(end.year, end.month, 1)

    while current <= end_month:
        months.append((current.year, current.month))
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)

    return months
