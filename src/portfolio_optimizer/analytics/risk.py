"""
risk.py

Single responsibility: turn a return series into a covariance matrix,
and compute portfolio-level expected return / variance / volatility
from weights + statistics.

These are deliberately small, pure functions with no dependency on any
specific optimizer (CVXPY, scipy, etc.) — the optimization layer will
CALL these functions as its objective/constraint building blocks,
rather than each optimizer reimplementing portfolio math itself. This
avoids duplicated logic and keeps the math independently unit-testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import TRADING_DAYS_PER_YEAR
from portfolio_optimizer.utils.validation import (
    validate_weights_dimension,
    validate_weights_sum_to_one,
)


def calculate_annualized_covariance_matrix(
    returns: pd.DataFrame,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """
    Estimate the annualized covariance matrix of asset returns.

    Daily covariance is annualized by multiplying by the number of
    trading days per year. This follows from the same i.i.d.-daily-
    returns assumption used to annualize expected returns (Milestone 2):
    under that assumption, variance scales linearly with time, so
    Cov_annual = Cov_daily * trading_days_per_year.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily simple returns, one column per ticker (from returns.py).
    trading_days_per_year : int, default from config
        Number of trading days used to annualize.

    Returns
    -------
    pd.DataFrame
        Annualized covariance matrix, indexed and columned by ticker
        (n_assets x n_assets, symmetric).
    """
    if returns.empty:
        raise ValueError("Return data is empty; cannot estimate covariance.")

    daily_covariance = returns.cov()
    return daily_covariance * trading_days_per_year


def calculate_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the correlation matrix of asset returns.

    Correlation is the standardized (unit-free, bounded in [-1, 1])
    version of covariance: corr_ij = cov_ij / (std_i * std_j). It is
    primarily a human-readability / diagnostic tool for understanding
    how assets relate to each other; the optimizer uses the covariance
    matrix directly, not correlation.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily (or any-frequency) simple returns, one column per ticker.
        Correlation is scale-invariant, so annualizing is not required
        here the way it is for covariance.

    Returns
    -------
    pd.DataFrame
        Correlation matrix, indexed and columned by ticker.
    """
    if returns.empty:
        raise ValueError("Return data is empty; cannot estimate correlation.")

    return returns.corr()


def calculate_portfolio_expected_return(
    weights: np.ndarray,
    expected_returns: pd.Series,
) -> float:
    """
    Calculate a portfolio's expected return: E[R_p] = w^T * mu.

    Intuition: the portfolio's expected return is simply the weighted
    average of each asset's expected return, where the weights are the
    fraction of capital allocated to each asset.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights, one per asset, summing to 1.
    expected_returns : pd.Series
        Annualized expected return per asset (from returns.py), indexed
        by ticker. Order must match `weights`.

    Returns
    -------
    float
        Annualized expected portfolio return.
    """
    validate_weights_dimension(weights, expected_length=len(expected_returns))
    validate_weights_sum_to_one(weights)

    return float(np.dot(weights, expected_returns.values))


def calculate_portfolio_variance(
    weights: np.ndarray,
    covariance_matrix: pd.DataFrame,
) -> float:
    """
    Calculate a portfolio's variance: Var(R_p) = w^T * Sigma * w.

    Intuition: this quadratic form sums each asset's own risk
    (diagonal terms, weighted by w_i^2) plus every pairwise co-movement
    effect (off-diagonal terms, weighted by w_i * w_j). Negatively
    correlated pairs subtract from total variance — this is the
    mathematical source of diversification benefit.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights, one per asset, summing to 1.
    covariance_matrix : pd.DataFrame
        Annualized covariance matrix (from
        calculate_annualized_covariance_matrix). Row/column order must
        match `weights`.

    Returns
    -------
    float
        Annualized portfolio variance (units: return^2).
    """
    validate_weights_dimension(weights, expected_length=covariance_matrix.shape[0])
    validate_weights_sum_to_one(weights)

    sigma = covariance_matrix.values
    return float(weights.T @ sigma @ weights)


def calculate_portfolio_volatility(
    weights: np.ndarray,
    covariance_matrix: pd.DataFrame,
) -> float:
    """
    Calculate a portfolio's volatility (annualized standard deviation):
    sigma_p = sqrt(w^T * Sigma * w).

    Volatility is the standard risk figure reported to investors
    (e.g., "this portfolio has 15% annualized volatility") because it
    is in the same units as returns themselves, unlike variance.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights, one per asset, summing to 1.
    covariance_matrix : pd.DataFrame
        Annualized covariance matrix. Row/column order must match
        `weights`.

    Returns
    -------
    float
        Annualized portfolio volatility (same units as returns).
    """
    variance = calculate_portfolio_variance(weights, covariance_matrix)
    return float(np.sqrt(variance))
