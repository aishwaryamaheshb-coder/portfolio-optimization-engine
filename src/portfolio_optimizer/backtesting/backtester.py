"""
backtester.py

Single responsibility: orchestrate the out-of-sample backtest workflow
— split data into train/test, estimate weights on train only, freeze
those weights, evaluate on test, and compile a comparison table against
Equal Weight and Market Benchmark.

This module contains NO new math of its own. Every calculation is
delegated to modules already built and independently verified:
  - returns.py / risk.py for return & covariance estimation
  - mean_variance.py for weight optimization
  - performance_metrics.py for annualized return/volatility/Sharpe/
    drawdown
  - benchmarks.py for the two baseline return series
This file's only job is correctly sequencing those pieces so that
optimization strictly only ever sees training data.
"""

from __future__ import annotations

import pandas as pd

from config.settings import RISK_FREE_RATE_ANNUAL
from portfolio_optimizer.analytics.performance_metrics import (
    calculate_annualized_return,
    calculate_annualized_volatility,
    calculate_maximum_drawdown,
    calculate_sharpe_ratio,
)
from portfolio_optimizer.analytics.returns import (
    calculate_annualized_expected_returns,
    calculate_simple_returns,
)
from portfolio_optimizer.analytics.risk import calculate_annualized_covariance_matrix
from portfolio_optimizer.backtesting.benchmarks import (
    calculate_equal_weight_returns,
    fetch_market_benchmark_returns,
)
from portfolio_optimizer.optimization.base_optimizer import PortfolioOptimizer


def split_train_test_prices(
    prices: pd.DataFrame, train_end_date: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a price DataFrame into a training window and a strictly
    later testing window, at a fixed chronological boundary.

    This hard split is the entire mechanism that prevents look-ahead
    bias: nothing in the training window can "see" anything from the
    testing window, because they are literally disjoint slices of time.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, indexed by date.
    train_end_date : str
        The last date (inclusive) included in the training window.
        Everything strictly after this date becomes the test window.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_prices, test_prices).

    Raises
    ------
    ValueError
        If the split produces an empty train or test window.
    """
    train_prices = prices.loc[:train_end_date]
    test_prices = prices.loc[train_end_date:].iloc[1:]  # exclude the boundary day itself

    if train_prices.empty or test_prices.empty:
        raise ValueError(
            f"train_end_date={train_end_date} produced an empty train "
            "or test window. Check that it falls strictly within the "
            "price data's date range, with room on both sides."
        )

    return train_prices, test_prices


def evaluate_strategy_performance(
    realized_returns: pd.Series,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
) -> dict[str, float]:
    """
    Compute the standard performance metric bundle for a single
    strategy's realized return series.

    Parameters
    ----------
    realized_returns : pd.Series
        A strategy's actual period-by-period returns over the
        evaluation window.
    risk_free_rate : float, default from config

    Returns
    -------
    dict[str, float]
        Keys: 'Annual Return', 'Annual Volatility', 'Sharpe Ratio',
        'Max Drawdown'.
    """
    annual_return = calculate_annualized_return(realized_returns)
    annual_volatility = calculate_annualized_volatility(realized_returns)
    sharpe = calculate_sharpe_ratio(annual_return, annual_volatility, risk_free_rate)
    max_drawdown = calculate_maximum_drawdown(realized_returns)

    return {
        "Annual Return": annual_return,
        "Annual Volatility": annual_volatility,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
    }


def run_backtest(
    prices: pd.DataFrame,
    train_end_date: str,
    optimizer_class: type[PortfolioOptimizer],
    optimizer_kwargs: dict | None = None,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
    benchmark_ticker: str = "SPY",
) -> pd.DataFrame:
    """
    Run the full out-of-sample backtest: train an optimizer on the
    training window only, freeze its weights, evaluate realized
    out-of-sample performance, and compare against Equal Weight and
    a Market Benchmark over the identical test window.

    Workflow (see Milestone 7 theory for why each step matters):
      1. Split prices into train/test at `train_end_date`.
      2. Estimate expected returns & covariance from TRAIN prices only.
      3. Solve for optimal weights using `optimizer_class` (e.g.,
         MaximumSharpeOptimizer) — this optimizer has never seen the
         test period's data.
      4. Freeze those weights and apply them to TEST returns to get
         the strategy's genuine out-of-sample realized returns.
      5. Build Equal Weight and Market Benchmark realized returns over
         the same test window, for a fair, like-for-like comparison.
      6. Evaluate all three with identical metrics and compile a
         results table.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices for the full universe, spanning both the
        intended train and test periods.
    train_end_date : str
        Last date (inclusive) of the training window.
    optimizer_class : type[PortfolioOptimizer]
        Which optimizer to train (e.g., MinimumVarianceOptimizer or
        MaximumSharpeOptimizer).
    optimizer_kwargs : dict, optional
        Extra keyword arguments forwarded to the optimizer's
        constructor (e.g., {'max_weight': 0.4}).
    risk_free_rate : float, default from config
    benchmark_ticker : str, default "SPY"
        Ticker used for the Market Benchmark comparison.

    Returns
    -------
    pd.DataFrame
        Results table: one row per strategy ('Optimized Portfolio',
        'Equal Weight', 'Market Benchmark'), columns 'Annual Return',
        'Annual Volatility', 'Sharpe Ratio', 'Max Drawdown'.
    """
    optimizer_kwargs = optimizer_kwargs or {}

    train_prices, test_prices = split_train_test_prices(prices, train_end_date)

    # --- Train: estimate statistics and solve weights on TRAIN data only ---
    train_returns = calculate_simple_returns(train_prices)
    train_expected_returns = calculate_annualized_expected_returns(train_returns)
    train_covariance = calculate_annualized_covariance_matrix(train_returns)

    optimizer = optimizer_class(
        train_expected_returns, train_covariance, **optimizer_kwargs
    )
    frozen_weights = optimizer.optimize()

    # --- Test: apply frozen weights to unseen data ---
    test_returns = calculate_simple_returns(test_prices)
    optimized_realized_returns = test_returns.dot(frozen_weights)

    # --- Baselines, evaluated over the identical test window ---
    equal_weight_returns = calculate_equal_weight_returns(test_returns)

    test_start_date = str(test_prices.index.min().date())
    test_end_date = str(test_prices.index.max().date())
    market_returns = fetch_market_benchmark_returns(
        start_date=test_start_date,
        end_date=test_end_date,
        benchmark_ticker=benchmark_ticker,
    )

    results = {
        "Optimized Portfolio": evaluate_strategy_performance(
            optimized_realized_returns, risk_free_rate
        ),
        "Equal Weight": evaluate_strategy_performance(
            equal_weight_returns, risk_free_rate
        ),
        "Market Benchmark": evaluate_strategy_performance(
            market_returns, risk_free_rate
        ),
    }

    return pd.DataFrame(results).T
