"""Tests for deflated_sharpe.py — DSR statistical corrections."""

import pytest
import math

from evaluation.deflated_sharpe import (
    _norm_cdf, _norm_ppf, expected_max_sharpe,
    sharpe_std_error, deflated_sharpe_ratio,
)


class TestNormCDF:
    def test_cdf_at_zero(self):
        """CDF(0) = 0.5 for standard normal."""
        assert _norm_cdf(0.0) == pytest.approx(0.5)

    def test_cdf_at_negative_inf(self):
        assert _norm_cdf(-10.0) < 0.001

    def test_cdf_at_positive_inf(self):
        assert _norm_cdf(10.0) > 0.999

    def test_cdf_symmetry(self):
        """CDF(-x) + CDF(x) = 1."""
        for x in [0.5, 1.0, 1.96, 2.576]:
            assert _norm_cdf(-x) + _norm_cdf(x) == pytest.approx(1.0)

    def test_cdf_at_196(self):
        """CDF(1.96) ≈ 0.975 (standard 95% CI boundary)."""
        assert _norm_cdf(1.96) == pytest.approx(0.975, abs=0.001)


class TestNormPPF:
    def test_ppf_at_05(self):
        """PPF(0.5) = 0 (median of standard normal)."""
        assert _norm_ppf(0.5) == 0.0

    def test_ppf_at_0975(self):
        """PPF(0.975) ≈ 1.96."""
        assert _norm_ppf(0.975) == pytest.approx(1.96, abs=0.01)

    def test_ppf_at_0(self):
        assert _norm_ppf(0.0) == float("-inf")

    def test_ppf_at_1(self):
        assert _norm_ppf(1.0) == float("inf")

    def test_cdf_ppf_roundtrip(self):
        """CDF(PPF(p)) should return p."""
        for p in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
            x = _norm_ppf(p)
            p_back = _norm_cdf(x)
            assert p_back == pytest.approx(p, abs=1e-6)

    def test_ppf_monotonic(self):
        """PPF should be strictly increasing."""
        probs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
        values = [_norm_ppf(p) for p in probs]
        for i in range(1, len(values)):
            assert values[i] > values[i-1]


class TestExpectedMaxSharpe:
    def test_one_experiment_returns_zero(self):
        assert expected_max_sharpe(1) == 0.0

    def test_increases_with_n(self):
        """More experiments = higher expected max Sharpe from noise."""
        e5 = expected_max_sharpe(5)
        e20 = expected_max_sharpe(20)
        e100 = expected_max_sharpe(100)
        assert e5 < e20 < e100

    def test_positive_for_n_gt_1(self):
        assert expected_max_sharpe(2) > 0
        assert expected_max_sharpe(10) > 0

    def test_reasonable_for_20_experiments(self):
        """With 20 experiments, expected max Sharpe should be ~1.5-2.5."""
        e = expected_max_sharpe(20)
        assert 1.0 < e < 3.0


class TestSharpeStdError:
    def test_decreases_with_more_data(self):
        """Standard error should decrease with more observations."""
        se100 = sharpe_std_error(1.0, 100, 0.0, 3.0)
        se400 = sharpe_std_error(1.0, 400, 0.0, 3.0)
        assert se400 < se100

    def test_one_day_returns_inf(self):
        assert sharpe_std_error(1.0, 1, 0.0, 3.0) == float("inf")

    def test_normal_distribution_baseline(self):
        """For normal returns (skew=0, kurt=3), SE ≈ 1/sqrt(T)."""
        se = sharpe_std_error(0.0, 252, 0.0, 3.0)
        expected = 1.0 / math.sqrt(252)
        assert se == pytest.approx(expected, rel=0.01)


class TestDeflatedSharpeRatio:
    def test_returns_tuple(self):
        pnls = [10.0 + i * 0.5 for i in range(100)]
        dsr, pval = deflated_sharpe_ratio(2.0, pnls, 5, 100)
        assert isinstance(dsr, float)
        assert isinstance(pval, float)

    def test_p_value_range(self):
        pnls = [10.0 + i * 0.5 for i in range(100)]
        _, pval = deflated_sharpe_ratio(2.0, pnls, 5, 100)
        assert 0.0 <= pval <= 1.0

    def test_high_sharpe_low_p_value(self):
        """Strong Sharpe with few experiments should have low p-value."""
        pnls = [50.0 + (i % 5) * 2.0 for i in range(200)]
        _, pval = deflated_sharpe_ratio(3.0, pnls, 2, 200)
        assert pval < 0.1

    def test_more_experiments_higher_p_value(self):
        """More experiments = harder to survive DSR correction."""
        pnls = [10.0 + i * 0.1 for i in range(100)]
        _, p_few = deflated_sharpe_ratio(1.5, pnls, 3, 100)
        _, p_many = deflated_sharpe_ratio(1.5, pnls, 50, 100)
        assert p_many >= p_few

    def test_insufficient_data(self):
        dsr, pval = deflated_sharpe_ratio(1.0, [1.0, 2.0], 5, 5)
        assert pval == 1.0
