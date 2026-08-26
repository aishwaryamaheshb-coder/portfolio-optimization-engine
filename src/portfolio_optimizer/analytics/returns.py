"""
returns.py

Single responsibility: convert a price DataFrame into return series and
estimate expected (annualized) returns.

Design notes
------------
- All functions are pure: given a DataFrame/Series input, they return a
  new DataFrame/Series with no side effects and no I/O. This makes them
  trivially unit-testable with small, hand-constructed price fixtures.
- We support both simple and log returns for completeness, but the
  project standardizes on SIMPLE returns for all portfolio-level math
  (expected return, covariance, portfolio variance), because simple
  returns are the only return type that aggregates correctly across
  assets: portfolio return = sum(weight_i * simple_return_i). Log
  returns aggregate correctly across TIME instead, which is not the
  property we need for cross-sectional portfolio construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import TRADING_DAYS_PER_YEAR


def calculate_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily simple (arithmetic) returns from a price DataFrame.

    R_t = (P_t - P_{t-1}) / P_{t-1}

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, indexed by date, one column per ticker.

    Returns
    -------
    pd.DataFrame
        Daily simple returns, same columns as `prices`, with one fewer
        row (the first date has no prior price to compute a return
        against, so it is dropped rather than left as NaN).
    """
    _validate_price_data(prices)
    returns = prices.pct_change()
    return returns.dropna(how="all")


def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily logarithmic (continuously compounded) returns.

    r_t = ln(P_t / P_{t-1})

    Provided for statistical completeness (e.g., time-additive
    properties, distributional assumptions) but NOT used for portfolio
    return/variance aggregation in this project — see module docstring.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, indexed by date, one column per ticker.

    Returns
    -------
    pd.DataFrame
        Daily log returns, same columns as `prices`, one fewer row.
    """
    _validate_price_data(prices)
    log_returns = np.log(prices / prices.shift(1))
    return log_returns.dropna(how="all")


def calculate_annualized_expected_returns(
    returns: pd.DataFrame,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """
    Estimate annualized expected return per asset from a daily return
    series, using the historical mean daily return.

    Intuition: the mean daily return is our best simple estimate of a
    "typical day," and multiplying by the number of trading days in a
    year scales that typical day up to a typical year. This is the
    standard, simplest estimator used in Markowitz-style optimization
    (as opposed to more advanced approaches like CAPM-implied returns
    or shrinkage estimators, which are valid extensions but out of
    scope for this project's core implementation).

    mu_annual = mean(daily_returns) * trading_days_per_year

    Parameters
    ----------
    returns : pd.DataFrame
        Daily simple returns, one column per ticker.
    trading_days_per_year : int, default from config
        Number of trading days used to annualize.

    Returns
    -------
    pd.Series
        Annualized expected return per ticker, indexed by ticker.
    """
    _validate_return_data(returns)
    return returns.mean() * trading_days_per_year


def _validate_price_data(prices: pd.DataFrame) -> None:
    """Guard against common price-data mistakes before computing returns."""
    if prices.empty:
        raise ValueError("Price data is empty; cannot calculate returns.")
    if (prices <= 0).any().any():
        raise ValueError(
            "Price data contains zero or negative values, which is "
            "invalid for return calculation."
        )


def _validate_return_data(returns: pd.DataFrame) -> None:
    """Guard against common return-data mistakes before aggregating."""
    if returns.empty:
        raise ValueError("Return data is empty; cannot estimate expected returns.")
