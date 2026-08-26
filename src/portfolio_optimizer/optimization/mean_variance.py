"""
mean_variance.py

Concrete portfolio optimizers built on CVXPY:
  - MinimumVarianceOptimizer: minimizes w^T*Sigma*w directly. A clean,
    textbook convex QP.
  - MaximumSharpeOptimizer: maximizes the Sharpe ratio. This is NOT
    directly convex (it's a ratio of a linear and a square-root-of-
    quadratic term), so we use the standard Cornuejols & Tütüncü
    variable-substitution reformulation to convert it into an
    equivalent convex QP that CVXPY can solve reliably. See the
    docstring on MaximumSharpeOptimizer for the full derivation.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from config.settings import RISK_FREE_RATE_ANNUAL
from portfolio_optimizer.optimization.base_optimizer import PortfolioOptimizer
from portfolio_optimizer.optimization.constraints import (
    budget_constraint,
    max_allocation_constraint,
    no_short_selling_constraint,
)


class MinimumVarianceOptimizer(PortfolioOptimizer):
    """
    Finds the portfolio weights that minimize portfolio variance,
    subject to being fully invested, no short-selling, and an optional
    maximum per-asset allocation.

    Convex optimization formulation:

        minimize    w^T * Sigma * w
        subject to  sum(w) == 1
                    w >= 0
                    w <= max_weight   (if specified)

    This is a direct, textbook Quadratic Program: the objective is a
    convex quadratic form (Sigma is positive semidefinite, see
    Milestone 5 theory), and every constraint is linear — exactly the
    QP structure CVXPY's default solvers are built to handle reliably.
    """

    def __init__(
        self,
        expected_returns,
        covariance_matrix,
        max_weight: float = 1.0,
    ) -> None:
        super().__init__(expected_returns, covariance_matrix)
        self.max_weight = max_weight

    def optimize(self) -> np.ndarray:
        """
        Solve the minimum-variance QP and return optimal weights.

        Returns
        -------
        np.ndarray
            Weights that minimize portfolio variance under the
            configured constraints.

        Raises
        ------
        RuntimeError
            If the solver fails to find an optimal solution (e.g., the
            constraints are infeasible, such as max_weight too small
            for the number of assets to sum to 1).
        """
        sigma = self.covariance_matrix.values
        weights = cp.Variable(self.n_assets)

        objective = cp.Minimize(cp.quad_form(weights, sigma))

        constraints = [
            budget_constraint(weights),
            no_short_selling_constraint(weights),
        ]
        if self.max_weight < 1.0:
            constraints.append(max_allocation_constraint(weights, self.max_weight))

        problem = cp.Problem(objective, constraints)
        problem.solve()

        _validate_solution(problem, weights)
        return weights.value


class MaximumSharpeOptimizer(PortfolioOptimizer):
    """
    Finds the portfolio weights that maximize the Sharpe ratio, subject
    to no short-selling and an optional maximum per-asset allocation.

    Why this needs a reformulation
    -------------------------------
    The Sharpe ratio, (w^T*mu - Rf) / sqrt(w^T*Sigma*w), is a ratio of
    a linear term and the square root of a quadratic term. Ratios of
    this shape are NOT convex in general, so we cannot hand this
    directly to a QP solver the way we did for Minimum Variance.

    The fix (Cornuejols & Tütüncü's standard substitution):
    Introduce a scaling variable kappa > 0 and a new variable y = w *
    kappa. Choose kappa so that the excess return term is normalized
    to exactly 1: y^T*mu - Rf*kappa = 1. Maximizing the Sharpe ratio
    is then equivalent to solving:

        minimize    y^T * Sigma * y
        subject to  y^T * mu - Rf * kappa == 1
                    sum(y) == kappa
                    y >= 0
                    kappa > 0

    This is once again a clean convex QP (the objective is the same
    quadratic form as before, just in terms of y). After solving, we
    recover the actual portfolio weights by rescaling back:

        w = y / kappa

    Intuitively: kappa is just a bookkeeping variable that lets us
    "normalize away" the ratio structure, solve a standard QP, and
    then undo the scaling at the end. The optimal portfolio's
    weights (the *proportions* it holds) are unaffected by this
    rescaling trick — only the intermediate math benefits from it.
    """

    def __init__(
        self,
        expected_returns,
        covariance_matrix,
        risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
        max_weight: float = 1.0,
    ) -> None:
        super().__init__(expected_returns, covariance_matrix)
        self.risk_free_rate = risk_free_rate
        self.max_weight = max_weight

    def optimize(self) -> np.ndarray:
        """
        Solve the reformulated Maximum Sharpe QP and return optimal
        weights (after undoing the kappa rescaling).

        Returns
        -------
        np.ndarray
            Weights that maximize the Sharpe ratio under the
            configured constraints.

        Raises
        ------
        RuntimeError
            If the solver fails to find an optimal solution.
        """
        sigma = self.covariance_matrix.values
        mu = self.expected_returns.values

        y = cp.Variable(self.n_assets)
        kappa = cp.Variable(nonneg=True)

        objective = cp.Minimize(cp.quad_form(y, sigma))

        constraints = [
            y @ mu - self.risk_free_rate * kappa == 1,
            cp.sum(y) == kappa,
            y >= 0,
        ]
        if self.max_weight < 1.0:
            # In the rescaled problem, the max-weight cap on w = y/kappa
            # becomes y <= max_weight * kappa.
            constraints.append(y <= self.max_weight * kappa)

        problem = cp.Problem(objective, constraints)
        problem.solve()

        _validate_solution(problem, y)
        if kappa.value is None or kappa.value <= 0:
            raise RuntimeError(
                "Maximum Sharpe optimization failed: kappa was not "
                "positive. This can happen if expected returns are "
                "all below the risk-free rate, making no portfolio "
                "achieve positive excess return."
            )

        weights = y.value / kappa.value
        return weights


def _validate_solution(problem: cp.Problem, weights: cp.Variable) -> None:
    """
    Shared post-solve validation for both optimizers: confirm the
    solver actually reached optimality, rather than silently returning
    None or a stale/infeasible value.

    Parameters
    ----------
    problem : cp.Problem
        The solved CVXPY problem.
    weights : cp.Variable
        The decision variable whose `.value` should now be populated.

    Raises
    ------
    RuntimeError
        If the problem status is not "optimal".
    """
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(
            f"Optimization failed to converge. Solver status: "
            f"'{problem.status}'. This usually means the constraints "
            "are infeasible (e.g., max_weight too restrictive for the "
            "number of assets) or the inputs are degenerate."
        )
