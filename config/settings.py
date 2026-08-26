"""
Global configuration for the Portfolio Optimization Engine.

Centralizing configuration here (instead of hardcoding values inside
functions) makes the engine easy to reconfigure for different universes
of assets, date ranges, or risk assumptions without touching business
logic. This is a standard production-engineering practice: separate
*what* the system operates on from *how* it operates.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Universe & date range defaults
# ---------------------------------------------------------------------------
# These are defaults only. Every function that uses them accepts overrides,
# so the engine (and Streamlit dashboard) can change these at runtime.

DEFAULT_TICKERS: list[str] = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]

DEFAULT_START_DATE: str = "2015-01-01"
DEFAULT_END_DATE: str = "2024-12-31"

# ---------------------------------------------------------------------------
# Trading calendar constants
# ---------------------------------------------------------------------------
# Used to annualize daily statistics (returns, volatility). 252 is the
# standard approximation for the number of trading days in a year.

TRADING_DAYS_PER_YEAR: int = 252

# ---------------------------------------------------------------------------
# Risk-free rate
# ---------------------------------------------------------------------------
# Used later for Sharpe Ratio calculation. Expressed as an annualized rate.
# A sensible default proxy is the short-term T-Bill yield; this should be
# treated as a placeholder to be replaced with a live rate if desired.

RISK_FREE_RATE_ANNUAL: float = 0.02
