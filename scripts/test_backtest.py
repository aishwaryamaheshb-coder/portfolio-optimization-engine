"""
scripts/test_backtest.py

Integration sanity-check: runs a real out-of-sample backtest using
live market data, comparing a Maximum Sharpe optimized portfolio
against Equal Weight and a market benchmark (SPY).

Run from the project root with:
    python scripts/test_backtest.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import DEFAULT_TICKERS, DEFAULT_START_DATE, DEFAULT_END_DATE
from portfolio_optimizer.data_layer.market_data import fetch_adjusted_close_prices
from portfolio_optimizer.optimization.mean_variance import MaximumSharpeOptimizer
from portfolio_optimizer.backtesting.backtester import run_backtest

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    print("Fetching full price history...")
    prices = fetch_adjusted_close_prices(
        tickers=DEFAULT_TICKERS,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )

    # Roughly an 80/20 train/test split by date, chosen so the test
    # window includes at least one full year for meaningful volatility
    # and drawdown statistics.
    train_end_date = "2022-12-31"

    print(f"Running backtest — training through {train_end_date}, testing after.\n")
    results = run_backtest(
        prices=prices,
        train_end_date=train_end_date,
        optimizer_class=MaximumSharpeOptimizer,
        optimizer_kwargs={"risk_free_rate": 0.02},
    )

    with pd.option_context("display.float_format", "{:.4f}".format):
        print(results)


if __name__ == "__main__":
    main()
