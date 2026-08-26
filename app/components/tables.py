"""
tables.py

Single responsibility: render tabular data (weight breakdowns, backtest
results) and provide CSV download buttons. Contains no computation —
purely a presentation layer over DataFrames the engine already produced.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_weights_table(weights: dict[str, float]) -> None:
    """
    Render a portfolio's weight allocation as a formatted Streamlit
    table (ticker, weight as a percentage).

    Parameters
    ----------
    weights : dict[str, float]
        Mapping of ticker -> weight.
    """
    weights_df = (
        pd.DataFrame(list(weights.items()), columns=["Ticker", "Weight"])
        .sort_values("Weight", ascending=False)
        .reset_index(drop=True)
    )
    weights_df["Weight"] = weights_df["Weight"].apply(lambda w: f"{w:.2%}")
    st.dataframe(weights_df, use_container_width=True, hide_index=True)


def render_backtest_results_table(results: pd.DataFrame) -> None:
    """
    Render the backtest comparison table (Optimized Portfolio vs.
    Equal Weight vs. Market Benchmark), formatted for readability.

    Parameters
    ----------
    results : pd.DataFrame
        Output of backtester.run_backtest(): one row per strategy,
        columns 'Annual Return', 'Annual Volatility', 'Sharpe Ratio',
        'Max Drawdown'.
    """
    display_df = results.copy()
    for column in ["Annual Return", "Annual Volatility", "Max Drawdown"]:
        display_df[column] = display_df[column].apply(lambda v: f"{v:.2%}")
    display_df["Sharpe Ratio"] = display_df["Sharpe Ratio"].apply(lambda v: f"{v:.3f}")

    st.dataframe(display_df, use_container_width=True)


def render_csv_download_button(
    data: pd.DataFrame, filename: str, label: str
) -> None:
    """
    Render a Streamlit download button that exports a DataFrame as CSV.

    Parameters
    ----------
    data : pd.DataFrame
        The data to export (weights table, backtest results, etc.).
    filename : str
        Filename offered to the user on download (e.g.,
        "portfolio_weights.csv").
    label : str
        Button label shown in the UI.
    """
    csv_bytes = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
    )
