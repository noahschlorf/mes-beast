"""
Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

Adjusts the observed Sharpe ratio for multiple testing, skewness, kurtosis,
and sample length. Uses only math + numpy (no scipy required).

Reference:
  Bailey, D.H. & Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting, and Non-Normality."
  Journal of Portfolio Management, 40(5), 94-107.
"""

import math
import numpy as np


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """
    Inverse standard normal CDF (quantile function).

    Uses rational approximation from Peter Acklam.
    Accurate to ~1.15e-9 for 0 < p < 1.
    """
    if p <= 0:
        return float("-inf")
    if p >= 1:
        return float("inf")
    if p == 0.5:
        return 0.0

    # Coefficients for rational approximation
    a = [
        -3.969683028665376e01, 2.209460984245205e02,
        -2.759285104469687e02, 1.383577518672690e02,
        -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02,
        -1.556989798598866e02, 6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e00, -2.549732539343734e00,
        4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    ]

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
              ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)

    return x


def expected_max_sharpe(n_experiments: int) -> float:
    """
    Expected maximum Sharpe ratio from N independent experiments
    under the null hypothesis of zero true Sharpe.

    Formula (Bailey & Lopez de Prado, 2014, Eq. 4):
    E[max(SR*)] ~ (1 - gamma) * Phi^{-1}(1 - 1/N)
                 + gamma * Phi^{-1}(1 - 1/(N*e))

    where gamma ~ 0.5772 (Euler-Mascheroni constant).
    """
    if n_experiments <= 1:
        return 0.0

    gamma = 0.5772156649015329  # Euler-Mascheroni constant

    p1 = max(1e-15, 1.0 - 1.0 / n_experiments)
    p2 = max(1e-15, 1.0 - 1.0 / (n_experiments * math.e))

    e_max_sr = (1.0 - gamma) * _norm_ppf(p1) + gamma * _norm_ppf(p2)
    return max(0.0, e_max_sr)


def sharpe_std_error(observed_sharpe: float, n_days: int,
                     skewness: float, kurtosis: float) -> float:
    """
    Standard error of the Sharpe ratio estimator accounting for
    non-normality (Lo 2002, Bailey & Lopez de Prado 2014).

    Var(SR) = (1/T) * (1 - gamma3 * SR + ((gamma4 - 1)/4) * SR^2)

    Where gamma3 = skewness, gamma4 = excess kurtosis.
    """
    if n_days <= 1:
        return float("inf")

    sr = observed_sharpe
    variance = (1.0 / n_days) * (
        1.0 - skewness * sr + ((kurtosis - 1.0) / 4.0) * sr * sr
    )

    # Clamp: variance can go negative with extreme skew/kurtosis
    variance = max(variance, 1e-10)
    return math.sqrt(variance)


def deflated_sharpe_ratio(observed_sharpe: float, daily_pnls: list[float],
                          n_experiments: int, n_days: int) -> tuple[float, float]:
    """
    Compute the Deflated Sharpe Ratio.

    Args:
        observed_sharpe: Annualized Sharpe ratio from OOS walk-forward
        daily_pnls: List of daily PnL values (raw floats)
        n_experiments: Total number of strategy variations tried
        n_days: Number of OOS trading days

    Returns:
        (dsr_statistic, p_value)

        dsr_statistic: The DSR test statistic (analogous to z-score)
        p_value: Probability of observing this Sharpe by chance
                 given N experiments and return distribution properties

    Interpretation:
        p_value < 0.05: Sharpe survives multiple testing correction
        p_value > 0.05: Sharpe may be a statistical artifact of data mining
    """
    if n_days < 10 or not daily_pnls:
        return 0.0, 1.0

    # De-annualize the Sharpe (formulas work in daily units)
    daily_sharpe_obs = observed_sharpe / math.sqrt(252)

    # Compute skewness and excess kurtosis of daily PnLs
    arr = np.array(daily_pnls, dtype=float)
    mean_pnl = float(np.mean(arr))
    std_pnl = float(np.std(arr, ddof=1))

    if std_pnl == 0:
        return 0.0, 1.0

    standardized = (arr - mean_pnl) / std_pnl
    skew = float(np.mean(standardized ** 3))
    kurt = float(np.mean(standardized ** 4) - 3.0)  # excess kurtosis

    # Expected max Sharpe from data mining (in daily units)
    e_max_sr = expected_max_sharpe(n_experiments) / math.sqrt(252)

    # Standard error of Sharpe
    se = sharpe_std_error(daily_sharpe_obs, n_days, skew, kurt)

    if se <= 0:
        return 0.0, 1.0

    # DSR test statistic
    dsr_stat = (daily_sharpe_obs - e_max_sr) / se

    # P-value: probability of observing this under the null
    p_value = 1.0 - _norm_cdf(dsr_stat)

    return dsr_stat, p_value
