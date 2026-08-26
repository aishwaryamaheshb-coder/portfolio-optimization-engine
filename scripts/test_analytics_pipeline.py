"""
scripts/test_analytics_pipeline.py

Integration sanity-check: runs real market data through the entire
analytics layer built so far (data_layer -> returns -> risk ->
performance_metrics) and prints the results for manual inspection.

This is NOT a unit test (those belong in tests/, using small hand-
constructed fixtures with mocked data). This script exists purely to
let you eyeball that the whole pipeline works end-to-end against real
yfinance data before we build the optimizer on top of it.

Run from the project root with:
    python scripts/test_analytics_pipeline.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config.settings import (
    DEFAULT_TICKERS,
    DEFAULT_START_DATE,
    DEFAULT_END_DATE,
    RISK_FREE_RATE_ANNUAL,
)
from portfolio_optimizer.data_layer.market_data import fetch_adjusted_close_prices
from portfolio_optimizer.analytics.returns import (
    calculate_simple_returns,
    calculate_annualized_expected_returns,
)
from portfolio_optimizer.analytics.risk import (
    calculate_annualized_covariance_matrix,
    calculate_correlation_matrix,
    calculate_portfolio_expected_return,
    calculate_portfolio_variance,
    calculate_portfolio_volatility,
)
from portfolio_optimizer.analytics.performance_metrics import (
    calculate_sharpe_ratio,
    calculate_maximum_drawdown,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    print("=" * 70)
    print("STEP 1: Fetching adjusted close prices")
    print("=" * 70)
    prices = fetch_adjusted_close_prices(
        tickers=DEFAULT_TICKERS,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )
    print(f"Prices shape: {prices.shape}")
    print(prices.tail(3))

    print("\n" + "=" * 70)
    print("STEP 2: Calculating daily simple returns")
    print("=" * 70)
    returns = calculate_simple_returns(prices)
    print(f"Returns shape: {returns.shape}")
    print(returns.tail(3))

    print("\n" + "=" * 70)
    print("STEP 3: Annualized expected returns per asset")
    print("=" * 70)
    expected_returns = calculate_annualized_expected_returns(returns)
    print(expected_returns)

    print("\n" + "=" * 70)
    print("STEP 4: Annualized covariance & correlation matrices")
    print("=" * 70)
    cov_matrix = calculate_annualized_covariance_matrix(returns)
    corr_matrix = calculate_correlation_matrix(returns)
    print("Covariance matrix:")
    print(cov_matrix.round(4))
    print("\nCorrelation matrix:")
    print(corr_matrix.round(4))

    print("\n" + "=" * 70)
    print("STEP 5: Equal-weight portfolio statistics")
    print("=" * 70)
    n_assets = len(expected_returns)
    equal_weights = np.array([1.0 / n_assets] * n_assets)
    print(f"Weights (equal-weighted): {equal_weights.round(4)}")

    port_return = calculate_portfolio_expected_return(equal_weights, expected_returns)
    port_variance = calculate_portfolio_variance(equal_weights, cov_matrix)
    port_volatility = calculate_portfolio_volatility(equal_weights, cov_matrix)

    print(f"Portfolio expected return: {port_return:.4%}")
    print(f"Portfolio variance:        {port_variance:.6f}")
    print(f"Portfolio volatility:      {port_volatility:.4%}")

    print("\n" + "=" * 70)
    print("STEP 6: Sharpe Ratio")
    print("=" * 70)
    sharpe = calculate_sharpe_ratio(
        portfolio_return=port_return,
        portfolio_volatility=port_volatility,
        risk_free_rate=RISK_FREE_RATE_ANNUAL,
    )
    print(f"Risk-free rate: {RISK_FREE_RATE_ANNUAL:.2%}")
    print(f"Sharpe Ratio:   {sharpe:.4f}")

    print("\n" + "=" * 70)
    print("STEP 7: Maximum Drawdown (of the equal-weight portfolio)")
    print("=" * 70)
    # Combine individual asset returns into the realized daily return
    # series of the equal-weight portfolio itself, then measure its
    # worst historical peak-to-trough decline.
    portfolio_daily_returns = returns.dot(equal_weights)
    max_drawdown = calculate_maximum_drawdown(portfolio_daily_returns)
    print(f"Maximum Drawdown: {max_drawdown:.4%}")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE — no exceptions raised.")
    print("=" * 70)


if __name__ == "__main__":
    main()