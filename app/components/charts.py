"""
charts.py

Single responsibility: render Plotly figures from portfolio data.

This module is intentionally the ONLY place in the codebase that
imports plotly — same isolation principle we applied to yfinance in
market_data.py. It contains no optimization or analytics logic itself;
it only turns already-computed DataFrames/weights into visual figures.
Each function returns a `go.Figure` rather than calling `st.plotly_chart`
directly, so these functions stay testable and usable outside Streamlit
(e.g., for ad-hoc scripts like the one used to sanity-check this
module).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def plot_efficient_frontier(
    frontier: pd.DataFrame,
    max_sharpe_point: tuple[float, float],
    min_variance_point: tuple[float, float],
    asset_points: pd.DataFrame | None = None,
) -> go.Figure:
    """
    Build an interactive Plotly chart of the Efficient Frontier, with
    the Maximum Sharpe and Minimum Variance portfolios marked distinctly.

    Parameters
    ----------
    frontier : pd.DataFrame
        Output of generate_efficient_frontier(): columns 'target_return'
        and 'volatility'.
    max_sharpe_point : tuple[float, float]
        (volatility, return) of the Maximum Sharpe portfolio.
    min_variance_point : tuple[float, float]
        (volatility, return) of the Minimum Variance portfolio.
    asset_points : pd.DataFrame, optional
        If provided, individual assets are also plotted as small
        reference points. Expected columns: 'ticker', 'volatility',
        'return'. Purely a visual aid — showing where each individual
        asset sits relative to the frontier makes the diversification
        benefit visually obvious (assets sit inside/right of the
        frontier; the frontier itself sits strictly to their left).

    Returns
    -------
    go.Figure
        The assembled Plotly figure. The caller (Streamlit app or a
        script) is responsible for actually displaying/saving it.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=frontier["volatility"],
            y=frontier["target_return"],
            mode="lines",
            name="Efficient Frontier",
            line=dict(color="#4C9EEB", width=3),
            hovertemplate="Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
        )
    )

    if asset_points is not None:
        fig.add_trace(
            go.Scatter(
                x=asset_points["volatility"],
                y=asset_points["return"],
                mode="markers+text",
                name="Individual Assets",
                text=asset_points["ticker"],
                textposition="top center",
                textfont=dict(color="#DDDDDD"),
                marker=dict(size=8, color="#888888", line=dict(width=1, color="#CCCCCC")),
                hovertemplate="%{text}<br>Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[max_sharpe_point[0]],
            y=[max_sharpe_point[1]],
            mode="markers",
            name="Maximum Sharpe Portfolio",
            marker=dict(size=16, color="gold", symbol="star", line=dict(width=1, color="white")),
            hovertemplate="Max Sharpe<br>Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[min_variance_point[0]],
            y=[min_variance_point[1]],
            mode="markers",
            name="Minimum Variance Portfolio",
            marker=dict(size=14, color="#00E676", symbol="diamond", line=dict(width=1, color="white")),
            hovertemplate="Min Variance<br>Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Efficient Frontier",
        xaxis_title="Annualized Volatility (Risk)",
        yaxis_title="Annualized Expected Return",
        xaxis_tickformat=".1%",
        yaxis_tickformat=".1%",
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font=dict(color="#EEEEEE"),
        xaxis=dict(gridcolor="#333333", zerolinecolor="#333333"),
        yaxis=dict(gridcolor="#333333", zerolinecolor="#333333"),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)"),
        hovermode="closest",
    )

    return fig


def plot_allocation_pie(weights: dict[str, float]) -> go.Figure:
    """
    Build an interactive Plotly pie chart of portfolio allocation.

    Parameters
    ----------
    weights : dict[str, float]
        Mapping of ticker -> weight (as produced by any
        PortfolioOptimizer, zipped with its asset universe).

    Returns
    -------
    go.Figure
        The assembled Plotly pie chart figure.
    """
    # Filter out negligible weights (e.g., 1e-10 numerical noise from
    # the solver) so the legend isn't cluttered with near-zero slices.
    filtered = {k: v for k, v in weights.items() if v > 1e-4}

    fig = go.Figure(
        data=[
            go.Pie(
                labels=list(filtered.keys()),
                values=list(filtered.values()),
                hole=0.4,
                textinfo="label+percent",
                hovertemplate="%{label}<br>Weight: %{value:.2%}<extra></extra>",
                marker=dict(line=dict(color="#000000", width=2)),
            )
        ]
    )

    fig.update_layout(
        title="Portfolio Allocation",
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font=dict(color="#EEEEEE"),
        showlegend=True,
    )

    return fig
