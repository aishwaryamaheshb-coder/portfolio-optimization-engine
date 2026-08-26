"""
scripts/test_market_data.py

A small runnable script to manually verify that market_data.py works
against the live yfinance API. This is NOT a unit test (unit tests
should mock the network call) — this is a quick sanity-check script
you run by hand during development.

Run from the project root with:
    python scripts/test_market_data.py
"""

import logging
import sys
from pathlib import Path

# Allow running this script directly without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DEFAULT_TICKERS, DEFAULT_START_DATE, DEFAULT_END_DATE
from portfolio_optimizer.data_layer.market_data import fetch_adjusted_close_prices

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    prices = fetch_adjusted_close_prices(
        tickers=DEFAULT_TICKERS,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
    )

    print("\nShape:", prices.shape)
    print("\nColumns:", list(prices.columns))
    print("\nFirst 5 rows:")
    print(prices.head())
    print("\nLast 5 rows:")
    print(prices.tail())
    print("\nMissing values per ticker:")
    print(prices.isna().sum())


if __name__ == "__main__":
    main()