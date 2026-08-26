"""
performance_metrics.py

Single responsibility: compute risk-adjusted and path-dependent
performance metrics — Sharpe Ratio and Maximum Drawdown.

Design notes
------------
- Sharpe Ratio is computed from scalar return/volatility/risk-free
  inputs, deliberately decoupled from how those scalars were derived
  (analytical w^T*Sigma*w math, or a realized backtest return series).
- Maximum Drawdown is fundamentally path-dependent — it requires the
  actual sequence of returns over time, not just their mean and
  variance — so it operates on a return time series (pd.Series),
  not scalars. This is why it lives in this module as a distinct
  function shape rather than being "just another Sharpe-like formula."
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import RISK_FREE_RATE_ANNUAL, TRADING_DAYS_PER_YEAR


def calculate_sharpe_ratio(
    portfolio_return: float,
    portfolio_volatility: float,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
) -> float:
    """
    Calculate the Sharpe Ratio: excess return per unit of risk.

    Sharpe = (E[R_p] - R_f) / sigma_p

    Intuition: measures how much extra return a portfolio earned above
    the risk-free rate, for each unit of volatility it took on. Higher
    is better — it means more reward for the same amount of risk.

    Parameters
    ----------
    portfolio_return : float
        Annualized expected (or realized) portfolio return.
    portfolio_volatility : float
        Annualized portfolio volatility (standard deviation).
    risk_free_rate : float, default from config
        Annualized risk-free rate, used as the baseline return an
        investor could achieve without taking on risk.

    Returns
    -------
    float
        The Sharpe Ratio.

    Raises
    ------
    ValueError
        If `portfolio_volatility` is zero, since the ratio is
        undefined (division by zero) for a riskless portfolio.
    """
    if portfolio_volatility == 0:
        raise ValueError(
            "Portfolio volatility is zero; Sharpe Ratio is undefined "
            "(division by zero). A zero-volatility portfolio has no "
            "risk to be 'rewarded' for."
        )

    excess_return = portfolio_return - risk_free_rate
    return excess_return / portfolio_volatility


def calculate_annualized_return(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Annualize a REALIZED return series (e.g., a backtested portfolio's
    actual day-by-day returns over a test period).

    Distinct from returns.calculate_annualized_expected_returns():
    that function estimates ex-ante expected returns per asset, as
    optimizer input. This function summarizes ex-post, already-realized
    performance of a single portfolio's return stream — a different
    responsibility, used for reporting backtest results.

    mu_annual = mean(realized_returns) * trading_days_per_year

    Parameters
    ----------
    returns : pd.Series
        A single portfolio's period-by-period realized simple returns.
    trading_days_per_year : int, default from config

    Returns
    -------
    float
        Annualized realized return.
    """
    if returns.empty:
        raise ValueError("Return series is empty; cannot annualize.")
    return float(returns.mean() * trading_days_per_year)


def calculate_annualized_volatility(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Annualize the volatility (standard deviation) of a REALIZED return
    series.

    sigma_annual = std(realized_returns) * sqrt(trading_days_per_year)

    Intuition: daily return variance scales linearly with time under
    the standard i.i.d.-returns assumption (same reasoning used to
    annualize the covariance matrix in risk.py), so standard deviation
    -- variance's square root -- scales with the square root of time.

    Parameters
    ----------
    returns : pd.Series
        A single portfolio's period-by-period realized simple returns.
    trading_days_per_year : int, default from config

    Returns
    -------
    float
        Annualized realized volatility.
    """
    if returns.empty:
        raise ValueError("Return series is empty; cannot annualize.")
    return float(returns.std() * np.sqrt(trading_days_per_year))


def calculate_maximum_drawdown(returns: pd.Series) -> float:
    """
    Calculate the Maximum Drawdown of a return time series: the worst
    peak-to-trough decline an investor would have experienced.

    Steps (see module/method docstrings for full derivation):
      1. Convert returns into a cumulative growth-of-$1 curve.
      2. Track the running peak (highest value reached so far).
      3. At each point, compute the drawdown = (current - peak) / peak.
      4. Maximum Drawdown = the most negative drawdown observed.

    Parameters
    ----------
    returns : pd.Series
        A single portfolio's period-by-period simple returns, in
        chronological order (e.g., the realized returns from a
        backtest, not annualized statistics).

    Returns
    -------
    float
        Maximum drawdown, expressed as a negative fraction (e.g.,
        -0.25 means a 25% peak-to-trough decline). Returns 0.0 if the
        portfolio value never fell below a prior peak.
    """
    if returns.empty:
        raise ValueError("Return series is empty; cannot calculate drawdown.")

    cumulative_returns = _calculate_cumulative_growth(returns)
    running_peak = cumulative_returns.cummax()
    drawdown_series = (cumulative_returns - running_peak) / running_peak

    return float(drawdown_series.min())


def _calculate_cumulative_growth(returns: pd.Series) -> pd.Series:
    """
    Convert a simple-return series into a cumulative growth-of-$1 curve.

    Each period's simple return compounds onto the previous cumulative
    value: growth_t = growth_{t-1} * (1 + R_t), starting from $1. This
    is the "if I invested $1 at the start, what is it worth over time"
    curve — the same building block used for both drawdown calculation
    here and cumulative-return charting in the dashboard later, which
    is why it's factored out as a shared, reusable helper.

    Parameters
    ----------
    returns : pd.Series
        Period-by-period simple returns, in chronological order.

    Returns
    -------
    pd.Series
        Cumulative growth curve, same index as `returns`, starting
        conceptually from a base value of 1.0.
    """
    return (1.0 + returns).cumprod()