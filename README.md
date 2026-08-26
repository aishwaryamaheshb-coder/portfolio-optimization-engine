# Portfolio Optimization Engine

A production-quality implementation of **Modern Portfolio Theory** using convex optimization, built to demonstrate quantitative finance fundamentals alongside real software engineering practice: layered architecture, single-responsibility modules, type hints, and independently-verified correctness at every stage.

**[![alt text](<Screenshot 2026-08-27 at 1.47.35 AM.png>) ![alt text](<Screenshot 2026-08-27 at 1.47.27 AM.png>) ![alt text](<Screenshot 2026-08-27 at 1.47.11 AM.png>)![alt text](<Screenshot 2026-08-27 at 1.47.01 AM.png>)]**

---

## What This Project Does

Given any set of stock tickers, this engine:

1. Pulls historical adjusted-close price data (`yfinance`)
2. Estimates expected returns and the asset covariance matrix
3. Solves for the **Minimum Variance** and **Maximum Sharpe Ratio** portfolios using convex quadratic programming (`CVXPY`)
4. Traces the full **Efficient Frontier**
5. Runs a genuine **out-of-sample backtest** — weights are estimated on a training period, frozen, and evaluated only on unseen later data — compared against an Equal-Weight portfolio and a market benchmark (e.g. SPY)
6. Presents everything in an interactive **Streamlit dashboard**

## Why This Project Is Interesting

- **Convex optimization, not heuristics.** Portfolio weights are found by solving real quadratic programs via CVXPY — including a non-trivial reformulation of the Maximum Sharpe problem (a non-convex ratio) into an equivalent convex QP using the standard Cornuejols–Tütüncü variable-substitution trick.
- **Honest backtesting.** The out-of-sample split is enforced at the code level — the optimizer's training window and the evaluation window are provably disjoint, avoiding look-ahead bias. (Backtest results on real data confirmed a well-known finding from the literature: naive 1/N diversification often beats mean-variance optimization out-of-sample — a real, reproduced result, not a cherry-picked win.)
- **Layered, testable architecture.** Data acquisition, financial math, optimization, backtesting, and the UI are fully decoupled — the entire engine runs headlessly with no Streamlit/Plotly dependency, and every layer was independently verified against hand-calculated examples during development.

## Architecture

portfolio-optimization-engine/
├── config/ # Centralized configuration (tickers, dates, risk-free rate)
├── src/portfolio_optimizer/
│ ├── data_layer/ # yfinance data acquisition (isolated, swappable)
│ ├── analytics/ # Returns, covariance, Sharpe Ratio, Max Drawdown
│ ├── optimization/ # CVXPY: Min-Variance, Max-Sharpe, Efficient Frontier
│ ├── backtesting/ # Train/test split, out-of-sample evaluation, benchmarks
│ └── utils/ # Shared validation helpers
├── app/ # Streamlit dashboard (thin presentation layer)
│ ├── streamlit_app.py
│ └── components/ # Sidebar, charts (Plotly), tables
├── scripts/ # Runnable integration/sanity-check scripts
└── tests/ # Unit tests (pytest)


**Dependency flow is strictly one-directional:** `data_layer → analytics → optimization → backtesting → app`. Lower layers never import from higher layers, and the UI layer (`app/`) contains no financial calculations of its own — it only calls and renders results from the engine below it.

## Core Concepts Implemented

| Concept | Where |
|---|---|
| Simple vs. log returns | `analytics/returns.py` |
| Covariance & correlation estimation | `analytics/risk.py` |
| Portfolio variance: w^T Σ w | `analytics/risk.py` |
| Sharpe Ratio & Maximum Drawdown | `analytics/performance_metrics.py` |
| Convex quadratic programming | `optimization/mean_variance.py` |
| No-short-selling / max-allocation constraints | `optimization/constraints.py` |
| Efficient Frontier generation | `optimization/efficient_frontier.py` |
| Out-of-sample backtesting | `backtesting/backtester.py` |

## Tech Stack

- **Python** — pandas, NumPy
- **CVXPY** — convex optimization (quadratic programming)
- **yfinance** — market data acquisition
- **Plotly** — interactive visualizations
- **Streamlit** — dashboard / UI

## Getting Started

```bash
git clone https://github.com/aishwaryamaheshb-coder/portfolio-optimization-engine.git
cd portfolio-optimization-engine

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

streamlit run app/streamlit_app.py
```

## Sample Output

**[Add 2-3 screenshots here: allocation pie chart, efficient frontier, backtest results table]**

## Possible Extensions

- Additional risk models (shrinkage covariance estimators, factor models)
- Black-Litterman expected-return estimation
- Transaction cost modeling in the backtester
- Rolling-window (walk-forward) backtesting instead of a single train/test split

## License

MIT

## Author

Aishwarya Mahesh — [www.linkedin.com/in/aishwarya-
mahesh-578143384] — [github.com/aishwaryamaheshb-coder]