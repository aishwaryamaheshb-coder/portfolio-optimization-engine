"""
market_data.py

Single responsibility: fetch historical *adjusted* close prices for a
list of tickers from Yahoo Finance via the `yfinance` library.

This is the ONLY file in the entire project that imports `yfinance`.
Every other module depends on the clean DataFrame this function returns,
not on yfinance itself. If Yahoo Finance changes its API/response format,
this is the only file that needs to change (Dependency Inversion).

Why adjusted close?
--------------------
Raw closing prices are distorted by stock splits and dividend payments,
both of which create artificial price jumps that have nothing to do with
an investor's actual realized return. Adjusted close retroactively
corrects the historical price series for these events, so that price
differences reflect true total return (as if dividends were reinvested).
Every downstream calculation in this project (returns, covariance,
Sharpe Ratio, drawdown) depends on this correctness — using raw close
would silently corrupt every statistic built on top of it.
"""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_adjusted_close_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Fetch historical adjusted close prices for a set of tickers.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols to fetch (e.g., ["AAPL", "MSFT"]). Must be
        non-empty.
    start_date : str
        Start of the historical window, in "YYYY-MM-DD" format.
    end_date : str
        End of the historical window, in "YYYY-MM-DD" format.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by trading date, with one column per ticker
        containing adjusted close prices. Rows are sorted chronologically.

    Raises
    ------
    ValueError
        If `tickers` is empty, or if yfinance returns no usable data
        (e.g., invalid tickers or an invalid date range).

    Notes
    -----
    Depending on the installed yfinance version, `auto_adjust` may
    default to True, in which case yfinance folds adjustment directly
    into the `Close` column and does not return a separate `Adj Close`
    column at all. This function handles both cases explicitly rather
    than assuming one behavior, so it is robust across yfinance versions.
    """
    _validate_inputs(tickers, start_date, end_date)

    logger.info(
        "Fetching adjusted close prices for %d tickers from %s to %s",
        len(tickers),
        start_date,
        end_date,
    )

    raw_data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=False,  # explicit: we want a distinct "Adj Close" column
        progress=False,
        group_by="column",
    )

    if raw_data.empty:
        raise ValueError(
            "yfinance returned no data. Check that the tickers "
            f"{tickers} and date range ({start_date} to {end_date}) "
            "are valid."
        )

    adjusted_close = _extract_adjusted_close(raw_data, tickers)
    adjusted_close = _clean_price_data(adjusted_close)

    logger.info(
        "Successfully fetched %d rows x %d tickers",
        adjusted_close.shape[0],
        adjusted_close.shape[1],
    )
    return adjusted_close


def _validate_inputs(tickers: list[str], start_date: str, end_date: str) -> None:
    """Validate function inputs before making any network calls."""
    if not tickers:
        raise ValueError("`tickers` must be a non-empty list of ticker symbols.")

    if pd.Timestamp(start_date) >= pd.Timestamp(end_date):
        raise ValueError(
            f"`start_date` ({start_date}) must be earlier than "
            f"`end_date` ({end_date})."
        )


def _extract_adjusted_close(
    raw_data: pd.DataFrame, tickers: list[str]
) -> pd.DataFrame:
    """
    Extract adjusted close prices from yfinance's raw output.

    Handles two possible yfinance response shapes:
      1. Multiple tickers -> MultiIndex columns, e.g. ("Adj Close", "AAPL").
      2. A single ticker -> flat columns, e.g. "Adj Close".

    Also handles the case where `auto_adjust=True` behavior leaks through
    and only a "Close" column exists (already adjusted), by falling back
    to "Close" with a warning.
    """
    if isinstance(raw_data.columns, pd.MultiIndex):
        top_level_fields = raw_data.columns.get_level_values(0)
        if "Adj Close" in top_level_fields:
            prices = raw_data["Adj Close"]
        elif "Close" in top_level_fields:
            logger.warning(
                "'Adj Close' not found; falling back to 'Close' "
                "(yfinance may have auto-adjusted prices already)."
            )
            prices = raw_data["Close"]
        else:
            raise ValueError(
                "Neither 'Adj Close' nor 'Close' found in yfinance response."
            )
        # Single ticker requests can still yield a MultiIndex with one column.
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])
    else:
        # Flat columns: single-ticker request.
        if "Adj Close" in raw_data.columns:
            prices = raw_data[["Adj Close"]].rename(
                columns={"Adj Close": tickers[0]}
            )
        elif "Close" in raw_data.columns:
            logger.warning(
                "'Adj Close' not found; falling back to 'Close' "
                "(yfinance may have auto-adjusted prices already)."
            )
            prices = raw_data[["Close"]].rename(columns={"Close": tickers[0]})
        else:
            raise ValueError(
                "Neither 'Adj Close' nor 'Close' found in yfinance response."
            )

    return prices


def _clean_price_data(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the extracted price DataFrame.

    - Sorts by date ascending (yfinance normally returns this already,
      but we don't want downstream code to depend on that assumption).
    - Drops any column that is entirely NaN (e.g., an invalid ticker
      that yfinance silently returned empty data for).
    - Leaves partial NaNs (e.g., a ticker that IPO'd later than others)
      untouched here; that is a decision for the analytics layer, which
      knows how it wants to align series (e.g., inner-join on dates).
    """
    prices = prices.sort_index(axis=0)

    fully_missing_columns = prices.columns[prices.isna().all()]
    if len(fully_missing_columns) > 0:
        logger.warning(
            "Dropping tickers with no data returned: %s",
            list(fully_missing_columns),
        )
        prices = prices.drop(columns=fully_missing_columns)

    if prices.empty:
        raise ValueError("No valid price data remained after cleaning.")

    return prices