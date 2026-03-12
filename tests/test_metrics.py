"""Tests for engine/metrics.py — Sharpe, PF, bootstrap, Monte Carlo."""

import pytest
import math
from datetime import date, timedelta

from engine.types import (
    Trade, DailyPnL, BacktestResult, OrderSide,
    APEX_STARTING_EQUITY, APEX_PROFIT_TARGET, APEX_MAX_TRAILING_DRAWDOWN,
    MES_POINT_VALUE,
)
from engine.metrics import (
    daily_sharpe, profit_factor, max_consecutive_losses,
    win_rate, avg_win_loss_ratio, max_drawdown_dollars,
    bootstrap_p_pass, bootstrap_significance, overfit_ratio,
    compute_all_metrics,
)


def _make_trade(net_pnl: float) -> Trade:
    from datetime import datetime
    return Trade(
        entry_time=datetime(2024, 6, 15, 10, 0),
        exit_time=datetime(2024, 6, 15, 10, 15),
        side=OrderSide.BUY, quantity=1,
        entry_price=5700.0, exit_price=5700.0 + net_pnl / MES_POINT_VALUE,
        gross_pnl=net_pnl + 1.24, commission=1.24, net_pnl=net_pnl,
        entry_tag="t", exit_tag="t", bars_held=15,
    )


def _make_daily_pnl(dt: date, pnl: float) -> DailyPnL:
    return DailyPnL(date=dt, pnl=pnl, trade_count=1 if pnl != 0 else 0)


class TestDailySharpe:
    def test_positive_sharpe(self, sample_daily_pnls):
        s = daily_sharpe(sample_daily_pnls)
        assert s > 0

    def test_annualized_by_default(self):
        pnls = [_make_daily_pnl(date(2024, 1, d+1), 10.0) for d in range(20)]
        s_ann = daily_sharpe(pnls, annualize=True)
        s_raw = daily_sharpe(pnls, annualize=False)
        assert s_ann == pytest.approx(s_raw * math.sqrt(252))

    def test_zero_variance_returns_zero(self):
        """All same PnL = zero std = zero Sharpe (not inf)."""
        pnls = [_make_daily_pnl(date(2024, 1, d+1), 50.0) for d in range(10)]
        s = daily_sharpe(pnls)
        assert s == 0.0

    def test_empty_returns_zero(self):
        assert daily_sharpe([]) == 0.0

    def test_one_day_returns_zero(self):
        pnls = [_make_daily_pnl(date(2024, 1, 1), 50.0)]
        assert daily_sharpe(pnls) == 0.0

    def test_includes_zero_days(self):
        """Zero-PnL days dilute the Sharpe (honest accounting)."""
        # Use varying positive PnLs so std > 0 (constant values trigger zero-variance guard)
        positive_only = [_make_daily_pnl(date(2024, 1, d+1), 40.0 + d * 5.0) for d in range(5)]
        with_zeros = positive_only + [_make_daily_pnl(date(2024, 1, d+6), 0.0) for d in range(5)]
        s_pos = daily_sharpe(positive_only)
        s_with = daily_sharpe(with_zeros)
        # Adding zero days should reduce the mean and thus the Sharpe
        assert s_pos > 0  # sanity: varying positives should have positive Sharpe
        assert s_with < s_pos

    def test_negative_sharpe(self):
        pnls = [_make_daily_pnl(date(2024, 1, d+1), -20.0 + (d * 0.1))
                for d in range(20)]
        s = daily_sharpe(pnls)
        assert s < 0


class TestProfitFactor:
    def test_profitable_strategy(self, sample_trades):
        pf = profit_factor(sample_trades)
        assert pf > 1.0

    def test_no_losers_returns_inf(self):
        trades = [_make_trade(25.0), _make_trade(30.0)]
        pf = profit_factor(trades)
        assert pf == float("inf")

    def test_no_winners_returns_zero(self):
        trades = [_make_trade(-25.0), _make_trade(-30.0)]
        pf = profit_factor(trades)
        assert pf == 0.0

    def test_empty_returns_zero(self):
        assert profit_factor([]) == 0.0

    def test_breakeven(self):
        trades = [_make_trade(50.0), _make_trade(-50.0)]
        pf = profit_factor(trades)
        assert pf == pytest.approx(1.0)


class TestMaxConsecutiveLosses:
    def test_basic(self, sample_trades):
        mcl = max_consecutive_losses(sample_trades)
        assert mcl >= 1

    def test_all_winners(self):
        trades = [_make_trade(25.0) for _ in range(5)]
        assert max_consecutive_losses(trades) == 0

    def test_all_losers(self):
        trades = [_make_trade(-25.0) for _ in range(5)]
        assert max_consecutive_losses(trades) == 5

    def test_empty(self):
        assert max_consecutive_losses([]) == 0

    def test_alternating(self):
        trades = [_make_trade(25.0), _make_trade(-15.0)] * 5
        assert max_consecutive_losses(trades) == 1


class TestWinRate:
    def test_60_percent(self):
        trades = [_make_trade(25.0)] * 6 + [_make_trade(-15.0)] * 4
        assert win_rate(trades) == pytest.approx(0.6)

    def test_empty(self):
        assert win_rate([]) == 0.0

    def test_all_winners(self):
        trades = [_make_trade(25.0)] * 5
        assert win_rate(trades) == pytest.approx(1.0)


class TestAvgWinLossRatio:
    def test_positive_ratio(self, sample_trades):
        ratio = avg_win_loss_ratio(sample_trades)
        assert ratio > 0

    def test_no_losses_returns_zero(self):
        trades = [_make_trade(25.0)]
        assert avg_win_loss_ratio(trades) == 0.0

    def test_no_wins_returns_zero(self):
        trades = [_make_trade(-25.0)]
        assert avg_win_loss_ratio(trades) == 0.0


class TestMaxDrawdownDollars:
    def test_no_drawdown(self):
        pnls = [_make_daily_pnl(date(2024, 1, d+1), 50.0) for d in range(5)]
        assert max_drawdown_dollars(pnls) == 0.0

    def test_simple_drawdown(self):
        pnls = [
            _make_daily_pnl(date(2024, 1, 1), 100.0),
            _make_daily_pnl(date(2024, 1, 2), -200.0),
            _make_daily_pnl(date(2024, 1, 3), 50.0),
        ]
        dd = max_drawdown_dollars(pnls)
        assert dd == pytest.approx(200.0)

    def test_empty(self):
        assert max_drawdown_dollars([]) == 0.0


class TestBootstrapPPass:
    def test_deterministic_with_seed(self, sample_trades):
        """Same seed should give same result."""
        p1 = bootstrap_p_pass(sample_trades, n_sims=100, seed=42)
        p2 = bootstrap_p_pass(sample_trades, n_sims=100, seed=42)
        assert p1 == p2

    def test_range_0_to_1(self, sample_trades):
        p = bootstrap_p_pass(sample_trades, n_sims=100, seed=42)
        assert 0.0 <= p <= 1.0

    def test_empty_returns_zero(self):
        assert bootstrap_p_pass([], n_sims=100) == 0.0

    def test_strong_strategy_higher_pass_rate(self):
        """Strategy with large consistent wins should have high p_pass."""
        strong = [_make_trade(200.0) for _ in range(50)]
        weak = [_make_trade(5.0) for _ in range(50)]
        p_strong = bootstrap_p_pass(strong, n_sims=1000, seed=42)
        p_weak = bootstrap_p_pass(weak, n_sims=1000, seed=42)
        assert p_strong > p_weak

    def test_losing_strategy_near_zero(self):
        """Losing strategy should have near-zero pass rate."""
        losers = [_make_trade(-50.0) for _ in range(20)]
        p = bootstrap_p_pass(losers, n_sims=100, seed=42)
        assert p < 0.05


class TestBootstrapSignificance:
    def test_deterministic(self, sample_trades):
        p1 = bootstrap_significance(sample_trades, n_resamples=100, seed=42)
        p2 = bootstrap_significance(sample_trades, n_resamples=100, seed=42)
        assert p1 == p2

    def test_losing_strategy_p_value_1(self):
        """Losing strategy should have p-value of 1.0."""
        losers = [_make_trade(-50.0) for _ in range(10)]
        p = bootstrap_significance(losers)
        assert p == 1.0

    def test_empty_returns_1(self):
        assert bootstrap_significance([]) == 1.0


class TestOverfitRatio:
    def test_low_overfitting(self):
        """Test Sharpe close to train = low overfitting."""
        ratio = overfit_ratio(2.0, 1.8)
        assert ratio == pytest.approx(0.9)
        assert ratio > 0.8

    def test_severe_overfitting(self):
        ratio = overfit_ratio(2.0, 0.5)
        assert ratio == pytest.approx(0.25)
        assert ratio < 0.5

    def test_negative_train_returns_zero(self):
        assert overfit_ratio(-1.0, 1.0) == 0.0

    def test_negative_test_returns_zero(self):
        assert overfit_ratio(2.0, -0.5) == 0.0

    def test_perfect_no_overfit(self):
        assert overfit_ratio(2.0, 2.0) == pytest.approx(1.0)


class TestComputeAllMetrics:
    def test_returns_all_keys(self, sample_trades, sample_daily_pnls):
        result = BacktestResult(
            trades=sample_trades,
            daily_pnls=sample_daily_pnls,
            final_equity=100500.0,
            peak_equity=100800.0,
            max_drawdown=300.0,
            is_busted=False,
            bust_bar=None,
            total_bars=1000,
            total_commission=12.40,
        )
        metrics = compute_all_metrics(result)
        required_keys = [
            "p_pass", "test_sharpe", "test_trades", "profit_factor",
            "win_rate", "avg_win_loss_ratio", "max_consecutive_losses",
            "max_drawdown", "p_value", "final_equity", "total_commission",
            "is_busted", "total_bars",
        ]
        for key in required_keys:
            assert key in metrics

    def test_overfit_ratio_when_train_provided(self, sample_trades, sample_daily_pnls):
        result = BacktestResult(
            trades=sample_trades, daily_pnls=sample_daily_pnls,
            final_equity=100500.0, peak_equity=100800.0,
            max_drawdown=300.0, is_busted=False, bust_bar=None,
            total_bars=1000, total_commission=12.40,
        )
        metrics = compute_all_metrics(result, train_sharpe=2.0)
        assert "overfit_ratio" in metrics
