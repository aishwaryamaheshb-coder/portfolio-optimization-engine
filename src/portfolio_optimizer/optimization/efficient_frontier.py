"""
efficient_frontier.py

Single responsibility: generate the Efficient Frontier by solving the
minimum-variance QP repeatedly across a sweep of target returns.

Design notes
------------
This module deliberately does NOT reimplement the QP from scratch.
It reuses the exact same "minimize w^T*Sigma*w subject to budget +
no-short-selling" structure as MinimumVarianceOptimizer, adding one
extra constraint per sweep step: the portfolio's expected return must
equal a specific target. This is only possible because constraints
were factored out into standalone, composable functions in
constraints.py back in Milestone 5 — avoiding duplicated QP-building
logic here.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from portfolio_optimizer.optimization.constraints import (
    budget_constraint,
    max_allocation_constraint,
    no_short_selling_constraint,
    target_return_equality_constraint,
)
from portfolio_optimizer.optimization.mean_variance import MinimumVarianceOptimizer


def generate_efficient_frontier(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    n_points: int = 50,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """
    Generate the Efficient Frontier: for a sweep of target returns
    ranging from the Minimum Variance portfolio's return up to the
    highest individual asset's return, solve for the minimum-variance
    portfolio achieving each target.

    Parameters
    ----------
    expected_returns : pd.Series
        Annualized expected return per asset, indexed by ticker.
    covariance_matrix : pd.DataFrame
        Annualized covariance matrix, indexed and columned by ticker.
    n_points : int, default 50
        Number of points to sample along the frontier. More points
        give a smoother curve at the cost of more solves.
    max_weight : float, default 1.0
        Maximum allocation to any single asset (no cap if 1.0).

    Returns
    -------
    pd.DataFrame
        One row per frontier point, columns:
          - 'target_return': the target used for that point
          - 'volatility': the resulting portfolio's annualized volatility
          - 'weights': a dict of {ticker: weight} for that point
        Points where the solver failed (e.g., an infeasible target
        given max_weight) are skipped rather than raising, since the
        goal is to trace as much of the achievable frontier as
        possible even if a few edge points are infeasible.
    """
    tickers = list(expected_returns.index)

    min_variance_portfolio = MinimumVarianceOptimizer(
        expected_returns, covariance_matrix, max_weight=max_weight
    ).optimize()
    min_return = float(np.dot(min_variance_portfolio, expected_returns.values))
    max_return = float(expected_returns.max())

    if max_return <= min_return:
        raise ValueError(
            "Cannot build a meaningful frontier: the highest individual "
            "asset return does not exceed the Minimum Variance "
            "portfolio's own return."
        )

    target_returns = np.linspace(min_return, max_return, n_points)

    frontier_rows = []
    for target in target_returns:
        result = _solve_min_variance_for_target(
            expected_returns, covariance_matrix, target, max_weight
        )
        if result is not None:
            volatility, weights = result
            frontier_rows.append(
                {
                    "target_return": target,
                    "volatility": volatility,
                    "weights": dict(zip(tickers, weights)),
                }
            )

    if not frontier_rows:
        raise RuntimeError(
            "No frontier points were solvable; check that constraints "
            "(e.g., max_weight) are not overly restrictive."
        )

    return pd.DataFrame(frontier_rows)


def _solve_min_variance_for_target(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    target_return: float,
    max_weight: float,
) -> tuple[float, np.ndarray] | None:
    """
    Solve a single minimum-variance QP for one specific target return.

    Returns
    -------
    tuple[float, np.ndarray] | None
        (volatility, weights) if solved successfully, otherwise None
        if this particular target return was infeasible.
    """
    sigma = covariance_matrix.values
    mu = expected_returns.values
    n_assets = len(expected_returns)

    weights = cp.Variable(n_assets)
    objective = cp.Minimize(cp.quad_form(weights, sigma))

    constraints = [
        budget_constraint(weights),
        no_short_selling_constraint(weights),
        target_return_equality_constraint(weights, mu, target_return),
    ]
    if max_weight < 1.0:
        constraints.append(max_allocation_constraint(weights, max_weight))

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if problem.status != cp.OPTIMAL or weights.value is None:
        return None

    volatility = float(np.sqrt(weights.value.T @ sigma @ weights.value))
    return volatility, weights.value