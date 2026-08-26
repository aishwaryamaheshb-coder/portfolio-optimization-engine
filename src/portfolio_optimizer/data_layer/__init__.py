"""
Data acquisition layer.

This package is intentionally the *only* place in the codebase that talks
to an external market data provider (yfinance). Every other layer of the
engine (analytics, optimization, backtesting) consumes clean pandas
DataFrames and has no knowledge of where the data came from.
"""
