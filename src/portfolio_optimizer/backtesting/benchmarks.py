"""
benchmarks.py

Single responsibility: build the realized return series for the two
baseline strategies every optimized portfolio gets compared against:
  - Equal Weight: naive 1/n allocation across the same asset universe.
  - Market Benchmark: a broad market index/ETF (e.g., SPY), fetched
    independently via the same data_layer used for the main universe.

Both functions return a pd.Series of realized daily simple returns,
the exact same shape as an optimized portfolio's realized returns
(returns.dot(weights)) — this shared shape is what lets backtester.py
evaluate all three strategies through one identical code path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_optimizer.analytics.returns import calculate_simple_returns
from portfolio_optimizer.data_layer.market_data import fetch_adjusted_close_prices


def calculate_equal_weight_returns(returns: pd.DataFrame) -> pd.Series:
    """
    Build the realized return series of a naive Equal Weight (1/n)
    portfolio over a given asset universe's return history.

    Intuition: this is the "did any of our optimization cleverness
    actually beat just splitting money evenly?" baseline. If an
    optimized strategy can't outperform this, the optimization added
    no value over the simplest possible allocation rule.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily simple returns, one column per ticker (typically the
        TEST-period returns, so this is directly comparable to the
        optimized portfolio's out-of-sample performance).

    Returns
    -------
    pd.Series
        Daily realized returns of the equal-weighted portfolio.
    """
    if returns.empty:
        raise ValueError("Return data is empty; cannot build equal-weight benchmark.")

    n_assets = returns.shape[1]
    equal_weights = np.full(n_assets, 1.0 / n_assets)
    return returns.dot(equal_weights)


def fetch_market_benchmark_returns(
    start_date: str,
    end_date: str,
    benchmark_ticker: str = "SPY",
) -> pd.Series:
    """
    Fetch and compute realized returns for a market benchmark (e.g.,
    an S&P 500 ETF), over a specific date range.

    Intuition: this is the standard bar for ANY active strategy —
    "did picking and weighting these specific assets outperform simply
    buying the broad market?" A strategy that can't beat this baseline
    isn't earning its complexity.

    Parameters
    ----------
    start_date : str
        Start of the period, "YYYY-MM-DD".
    end_date : str
        End of the period, "YYYY-MM-DD". Should match the test period
        used for the optimized portfolio, for a fair comparison.
    benchmark_ticker : str, default "SPY"
        Ticker to use as the market proxy. SPY (S&P 500 ETF) is the
        standard default; any single ticker works since this reuses
        the same fetch_adjusted_close_prices() function as the main
        universe.

    Returns
    -------
    pd.Series
        Daily realized returns of the benchmark over the period.
    """
    benchmark_prices = fetch_adjusted_close_prices(
        tickers=[benchmark_ticker], start_date=start_date, end_date=end_date
    )
    benchmark_returns = calculate_simple_returns(benchmark_prices)
    return benchmark_returns[benchmark_ticker]
