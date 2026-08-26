"""
constraints.py

Single responsibility: build reusable CVXPY constraint objects for
portfolio optimization problems.

Each function takes a CVXPY decision variable (and any needed
parameters) and returns a CVXPY Constraint. Keeping these as small,
standalone functions (rather than inlining them inside each optimizer
class) means:
  - No duplicated constraint code across MinimumVarianceOptimizer,
    MaximumSharpeOptimizer, and the future EfficientFrontier sweep.
  - Each constraint is independently unit-testable.
  - New optimizers can mix and match constraints without copy-pasting.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np


def budget_constraint(weights: cp.Variable) -> cp.Constraint:
    """
    Fully-invested (budget) constraint: weights must sum to 1.

    Analogous to an equality constraint Ex = e in standard LP form.
    Ensures the entire portfolio capital is allocated, with no
    leftover cash and no leverage.

    Parameters
    ----------
    weights : cp.Variable
        The portfolio weights decision variable.

    Returns
    -------
    cp.Constraint
        The constraint object, to be passed into a CVXPY Problem.
    """
    return cp.sum(weights) == 1


def no_short_selling_constraint(weights: cp.Variable) -> cp.Constraint:
    """
    No-short-selling constraint: every weight must be non-negative.

    Analogous to the x >= 0 nonnegativity constraint from standard LP
    form. Prevents the optimizer from assigning negative weight to an
    asset, which would represent betting against (shorting) it.

    Parameters
    ----------
    weights : cp.Variable
        The portfolio weights decision variable.

    Returns
    -------
    cp.Constraint
        The constraint object, to be passed into a CVXPY Problem.
    """
    return weights >= 0


def max_allocation_constraint(
    weights: cp.Variable, max_weight: float
) -> cp.Constraint:
    """
    Maximum allocation constraint: no single asset can exceed
    `max_weight` of the portfolio.

    Analogous to a linear inequality Ax <= b. Prevents the optimizer
    from concentrating the entire portfolio into one asset, which is
    a common real-world requirement (diversification mandates, risk
    limits) and also makes the resulting portfolios more realistic
    and interesting to analyze.

    Parameters
    ----------
    weights : cp.Variable
        The portfolio weights decision variable.
    max_weight : float
        Maximum fraction of the portfolio any single asset may hold
        (e.g., 0.4 means no asset can exceed 40%).

    Returns
    -------
    cp.Constraint
        The constraint object, to be passed into a CVXPY Problem.

    Raises
    ------
    ValueError
        If `max_weight` is not in (0, 1].
    """
    if not (0 < max_weight <= 1):
        raise ValueError(
            f"`max_weight` must be in (0, 1], got {max_weight}."
        )
    return weights <= max_weight


def target_return_constraint(
    weights: cp.Variable,
    expected_returns: np.ndarray,
    target_return: float,
) -> cp.Constraint:
    """
    Target return constraint: the portfolio's expected return must
    equal (at least) a specified target.

    Used by the Efficient Frontier sweep (Milestone 6): by solving
    "minimize variance subject to expected return == target" across
    many target values, we trace out the frontier point by point.

    Parameters
    ----------
    weights : cp.Variable
        The portfolio weights decision variable.
    expected_returns : np.ndarray
        Annualized expected return per asset, same order as `weights`.
    target_return : float
        The minimum expected portfolio return this solution must
        achieve.

    Returns
    -------
    cp.Constraint
        The constraint object, to be passed into a CVXPY Problem.
    """
    return weights @ expected_returns >= target_return


def target_return_equality_constraint(
    weights: cp.Variable,
    expected_returns: np.ndarray,
    target_return: float,
) -> cp.Constraint:
    """
    Target return constraint using strict equality rather than >=.

    Used specifically by the Efficient Frontier sweep: forcing equality
    (rather than >=) ensures each frontier point sits exactly at its
    intended target return, so the resulting (risk, return) pairs trace
    a precise curve rather than potentially "overshooting" the target
    at low-risk points where >= would otherwise be non-binding.

    Parameters
    ----------
    weights : cp.Variable
        The portfolio weights decision variable.
    expected_returns : np.ndarray
        Annualized expected return per asset, same order as `weights`.
    target_return : float
        The exact expected portfolio return this solution must achieve.

    Returns
    -------
    cp.Constraint
        The constraint object, to be passed into a CVXPY Problem.
    """
    return weights @ expected_returns == target_return