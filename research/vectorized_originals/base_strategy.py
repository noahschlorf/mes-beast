"""
Abstract base class for all MES/ES trading strategies.

All strategy implementations must inherit from BaseStrategy and implement
the three required methods: generate_signals, backtest, and get_metrics.
"""

from abc import ABC, abstractmethod
import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals from price data.

        Args:
            df: DataFrame with OHLCV price data.

        Returns:
            DataFrame with signal columns including at minimum:
            signal_time, direction, stop_distance, target_distance.
        """
        pass

    @abstractmethod
    def backtest(self, df: pd.DataFrame) -> dict:
        """Run backtest on price data using generated signals.

        Args:
            df: DataFrame with OHLCV price data.

        Returns:
            Dictionary with backtest results including at minimum:
            trades, win_rate, profit_factor, sharpe, max_drawdown,
            ev_per_trade, total_pnl, trade_log.
        """
        pass

    @abstractmethod
    def get_metrics(self) -> dict:
        """Return current strategy metrics summary.

        Returns:
            Dictionary with strategy performance metrics.
        """
        pass
