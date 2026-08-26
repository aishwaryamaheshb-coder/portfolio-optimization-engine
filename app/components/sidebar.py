"""
sidebar.py

Single responsibility: render the Streamlit sidebar and collect user
inputs into a single plain dict. Contains NO computation or engine
logic — purely an input-gathering layer, symmetric to how tables.py
and charts.py are purely output-rendering layers.
"""

from __future__ import annotations

from datetime import date

import streamlit as st

from config.settings import (
    DEFAULT_TICKERS,
    DEFAULT_START_DATE,
    DEFAULT_END_DATE,
    RISK_FREE_RATE_ANNUAL,
)


def render_sidebar() -> dict:
    """
    Render all sidebar input widgets and return the collected values.

    Returns
    -------
    dict
        Keys: 'tickers' (list[str]), 'start_date' (str), 'end_date'
        (str), 'train_end_date' (str), 'optimizer_choice' (str),
        'max_weight' (float), 'risk_free_rate' (float),
        'benchmark_ticker' (str).
    """
    st.sidebar.header("Portfolio Configuration")

    ticker_input = st.sidebar.text_input(
        "Tickers (comma-separated)",
        value=", ".join(DEFAULT_TICKERS),
        help="Enter any valid stock tickers, e.g. AAPL, MSFT, TSLA",
    )
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

    st.sidebar.subheader("Date Range")
    start_date = st.sidebar.date_input(
        "Start Date", value=date.fromisoformat(DEFAULT_START_DATE)
    )
    end_date = st.sidebar.date_input(
        "End Date", value=date.fromisoformat(DEFAULT_END_DATE)
    )

    st.sidebar.subheader("Backtest Split")
    train_end_date = st.sidebar.date_input(
        "Training Period Ends",
        value=date(2022, 12, 31),
        help=(
            "Weights are estimated using only data through this date, "
            "then frozen and evaluated on the remaining (unseen) period."
        ),
    )

    st.sidebar.subheader("Optimization Strategy")
    optimizer_choice = st.sidebar.selectbox(
        "Objective",
        options=["Maximum Sharpe Ratio", "Minimum Variance"],
    )

    st.sidebar.subheader("Constraints")
    max_weight = st.sidebar.slider(
        "Maximum Allocation per Asset",
        min_value=0.10,
        max_value=1.0,
        value=1.0,
        step=0.05,
        help="Caps how much of the portfolio any single asset can hold.",
    )
    st.sidebar.caption("No-short-selling is enforced (long-only) throughout.")

    st.sidebar.subheader("Other Parameters")
    risk_free_rate = st.sidebar.number_input(
        "Risk-Free Rate (annual)",
        min_value=0.0,
        max_value=0.20,
        value=RISK_FREE_RATE_ANNUAL,
        step=0.005,
        format="%.3f",
    )
    benchmark_ticker = st.sidebar.text_input("Market Benchmark Ticker", value="SPY")

    return {
        "tickers": tickers,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "train_end_date": str(train_end_date),
        "optimizer_choice": optimizer_choice,
        "max_weight": max_weight,
        "risk_free_rate": risk_free_rate,
        "benchmark_ticker": benchmark_ticker.strip().upper(),
    }
