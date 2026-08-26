"""
streamlit_app.py

Dashboard entry point. Wires together every layer of the engine built
across Milestones 1-7 into an interactive UI. Deliberately thin: this
file performs NO new financial calculations of its own — it only
calls existing, independently-tested functions and renders their
results.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from app.components.charts import plot_allocation_pie, plot_efficient_frontier
from app.components.sidebar import render_sidebar
from app.components.tables import (
    render_backtest_results_table,
    render_csv_download_button,
    render_weights_table,
)
from portfolio_optimizer.analytics.performance_metrics import calculate_sharpe_ratio
from portfolio_optimizer.analytics.returns import (
    calculate_annualized_expected_returns,
    calculate_simple_returns,
)
from portfolio_optimizer.analytics.risk import (
    calculate_annualized_covariance_matrix,
    calculate_portfolio_expected_return,
    calculate_portfolio_variance,
)
from portfolio_optimizer.backtesting.backtester import run_backtest
from portfolio_optimizer.data_layer.market_data import fetch_adjusted_close_prices
from portfolio_optimizer.optimization.efficient_frontier import (
    generate_efficient_frontier,
)
from portfolio_optimizer.optimization.mean_variance import (
    MaximumSharpeOptimizer,
    MinimumVarianceOptimizer,
)

st.set_page_config(page_title="Portfolio Optimization Engine", layout="wide")

OPTIMIZER_MAP = {
    "Maximum Sharpe Ratio": MaximumSharpeOptimizer,
    "Minimum Variance": MinimumVarianceOptimizer,
}


def main() -> None:
    st.title("Portfolio Optimization Engine")
    st.caption(
        "Modern Portfolio Theory, convex optimization, and out-of-sample "
        "backtesting, powered by CVXPY."
    )

    inputs = render_sidebar()

    if len(inputs["tickers"]) < 2:
        st.warning("Enter at least 2 tickers in the sidebar to begin.")
        return

    if not st.sidebar.button("Run Optimization", type="primary"):
        st.info("Configure your portfolio in the sidebar, then click **Run Optimization**.")
        return

    with st.spinner("Fetching market data..."):
        try:
            prices = fetch_adjusted_close_prices(
                tickers=inputs["tickers"],
                start_date=inputs["start_date"],
                end_date=inputs["end_date"],
            )
        except ValueError as e:
            st.error(f"Data fetch failed: {e}")
            return

    returns = calculate_simple_returns(prices)
    expected_returns = calculate_annualized_expected_returns(returns)
    covariance_matrix = calculate_annualized_covariance_matrix(returns)

    optimizer_class = OPTIMIZER_MAP[inputs["optimizer_choice"]]
    optimizer_kwargs = {"max_weight": inputs["max_weight"]}
    if optimizer_class is MaximumSharpeOptimizer:
        optimizer_kwargs["risk_free_rate"] = inputs["risk_free_rate"]

    try:
        optimizer = optimizer_class(expected_returns, covariance_matrix, **optimizer_kwargs)
        weights = optimizer.optimize()
    except RuntimeError as e:
        st.error(f"Optimization failed: {e}")
        return

    weights_dict = dict(zip(expected_returns.index, weights))
    port_return = calculate_portfolio_expected_return(weights, expected_returns)
    port_variance = calculate_portfolio_variance(weights, covariance_matrix)
    port_volatility = float(np.sqrt(port_variance))
    port_sharpe = calculate_sharpe_ratio(
        port_return, port_volatility, inputs["risk_free_rate"]
    )

    st.header("Optimized Portfolio")
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Annual Return", f"{port_return:.2%}")
    col2.metric("Annual Volatility", f"{port_volatility:.2%}")
    col3.metric("Sharpe Ratio", f"{port_sharpe:.3f}")

    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        st.plotly_chart(plot_allocation_pie(weights_dict), use_container_width=True)
    with table_col:
        st.subheader("Allocation")
        render_weights_table(weights_dict)
        weights_export_df = pd.DataFrame(
            list(weights_dict.items()), columns=["Ticker", "Weight"]
        )
        render_csv_download_button(
            weights_export_df, "portfolio_weights.csv", "Download Weights (CSV)"
        )

    st.header("Efficient Frontier")
    with st.spinner("Generating efficient frontier..."):
        frontier = generate_efficient_frontier(
            expected_returns, covariance_matrix, n_points=40, max_weight=inputs["max_weight"]
        )
        min_var_weights = MinimumVarianceOptimizer(
            expected_returns, covariance_matrix, max_weight=inputs["max_weight"]
        ).optimize()
        min_var_point = (
            float(np.sqrt(calculate_portfolio_variance(min_var_weights, covariance_matrix))),
            calculate_portfolio_expected_return(min_var_weights, expected_returns),
        )
        max_sharpe_weights = MaximumSharpeOptimizer(
            expected_returns,
            covariance_matrix,
            risk_free_rate=inputs["risk_free_rate"],
            max_weight=inputs["max_weight"],
        ).optimize()
        max_sharpe_point = (
            float(np.sqrt(calculate_portfolio_variance(max_sharpe_weights, covariance_matrix))),
            calculate_portfolio_expected_return(max_sharpe_weights, expected_returns),
        )
        asset_points = pd.DataFrame(
            {
                "ticker": expected_returns.index,
                "volatility": [
                    float(np.sqrt(covariance_matrix.loc[t, t]))
                    for t in expected_returns.index
                ],
                "return": expected_returns.values,
            }
        )

    st.plotly_chart(
        plot_efficient_frontier(frontier, max_sharpe_point, min_var_point, asset_points),
        use_container_width=True,
    )

    st.header("Out-of-Sample Backtest")
    st.caption(
        f"Weights estimated on data through {inputs['train_end_date']}, "
        "then frozen and evaluated on unseen, later data."
    )
    with st.spinner("Running backtest..."):
        try:
            backtest_results = run_backtest(
                prices=prices,
                train_end_date=inputs["train_end_date"],
                optimizer_class=optimizer_class,
                optimizer_kwargs=optimizer_kwargs,
                risk_free_rate=inputs["risk_free_rate"],
                benchmark_ticker=inputs["benchmark_ticker"],
            )
        except (ValueError, RuntimeError) as e:
            st.error(f"Backtest failed: {e}")
            return

    render_backtest_results_table(backtest_results)
    render_csv_download_button(
        backtest_results.reset_index(names="Strategy"),
        "backtest_results.csv",
        "Download Backtest Results (CSV)",
    )


if __name__ == "__main__":
    main()
