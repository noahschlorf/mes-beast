"""Trade logging with strategy column for multi-strategy support."""

import csv
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
TRADE_LOG = DATA_DIR / "paper_trades.csv"

FIELDS = [
    'date', 'strategy', 'time', 'direction', 'entry', 'stop', 'target',
    'exit', 'outcome', 'pnl_pts', 'pnl_dol', 'or_range', 'vwap_dist'
]


def init_data_dir():
    """Ensure the data directory exists."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def log_trades(trades, target_date, strategy_id):
    """Append trades to CSV log with strategy column.

    Args:
        trades: list of trade dicts with keys matching FIELDS
        target_date: date string (YYYY-MM-DD)
        strategy_id: e.g. 'STR-005'
    """
    init_data_dir()
    if not trades:
        return

    file_exists = TRADE_LOG.exists()
    with open(TRADE_LOG, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not file_exists:
            writer.writeheader()
        for trade in trades:
            trade['date'] = str(target_date)
            trade['strategy'] = strategy_id
            writer.writerow({k: trade.get(k, '') for k in FIELDS})


def load_all_trades(strategy_id=None):
    """Load trades from CSV, optionally filtered by strategy.

    Args:
        strategy_id: if provided, only return trades for this strategy

    Returns:
        list of trade dicts with pnl_dol and pnl_pts cast to float
    """
    if not TRADE_LOG.exists():
        return []

    trades = []
    with open(TRADE_LOG, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if strategy_id and row.get('strategy') != strategy_id:
                continue
            row['pnl_dol'] = float(row['pnl_dol']) if row.get('pnl_dol') else 0.0
            row['pnl_pts'] = float(row['pnl_pts']) if row.get('pnl_pts') else 0.0
            trades.append(row)
    return trades


def already_processed(target_date, strategy_id):
    """Check if a given date + strategy combo already has logged trades.

    Args:
        target_date: date or date string
        strategy_id: e.g. 'STR-005'

    Returns:
        True if trades already exist for this date + strategy
    """
    trades = load_all_trades(strategy_id)
    return str(target_date) in {t['date'] for t in trades}
