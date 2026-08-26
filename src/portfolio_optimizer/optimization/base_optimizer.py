"""
base_optimizer.py

Defines the common interface shared by every portfolio optimizer in
this project (Minimum Variance, Maximum Sharpe, and any future ones,
e.g., Black-Litterman).

Why an abstract base class here?
---------------------------------
Every optimizer we build takes the same core inputs (expected returns,
covariance matrix, constraint parameters) and produces the same core
output (a weights vector). Defining that shared contract explicitly:
  - Lets calling code (efficient_frontier.py, backtester.py, the
    Streamlit app) treat any optimizer interchangeably via
    `optimizer.optimize()`, without knowing which concrete subclass
    it's dealing with (polymorphism).
  - Forces every new optimizer to implement `optimize()`, preventing
    someone from adding a class that "forgets" the core method.
  - Centralizes shared setup logic (storing returns/covariance,
    basic validation) in one place instead of duplicating it in every
    optimizer subclass.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class PortfolioOptimizer(ABC):
    """
    Abstract base class for all portfolio optimizers.

    Subclasses must implement `optimize()`, which solves a specific
    convex optimization problem and returns portfolio weights.

    Attributes
    ----------
    expected_returns : pd.Series
        Annualized expected return per asset, indexed by ticker.
    covariance_matrix : pd.DataFrame
        Annualized covariance matrix, indexed and columned by ticker.
    n_assets : int
        Number of assets in the universe (derived from the inputs).
    """

    def __init__(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
    ) -> None:
        self._validate_inputs(expected_returns, covariance_matrix)
        self.expected_returns = expected_returns
        self.covariance_matrix = covariance_matrix
        self.n_assets = len(expected_returns)

    @abstractmethod
    def optimize(self) -> np.ndarray:
        """
        Solve the optimizer's convex problem and return portfolio
        weights.

        Returns
        -------
        np.ndarray
            Optimal portfolio weights, one per asset, in the same
            order as `expected_returns`. Sums to 1.
        """
        raise NotImplementedError

    @staticmethod
    def _validate_inputs(
        expected_returns: pd.Series, covariance_matrix: pd.DataFrame
    ) -> None:
        """
        Validate that inputs are non-empty and dimensionally
        consistent before any optimizer attempts to build a problem
        from them.
        """
        if expected_returns.empty:
            raise ValueError("`expected_returns` must not be empty.")

        if covariance_matrix.shape[0] != covariance_matrix.shape[1]:
            raise ValueError(
                "`covariance_matrix` must be square, got shape "
                f"{covariance_matrix.shape}."
            )

        if len(expected_returns) != covariance_matrix.shape[0]:
            raise ValueError(
                f"`expected_returns` has {len(expected_returns)} assets "
                f"but `covariance_matrix` has {covariance_matrix.shape[0]}; "
                "these must match."
            )
