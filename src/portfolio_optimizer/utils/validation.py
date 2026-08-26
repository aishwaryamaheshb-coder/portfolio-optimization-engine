"""
validation.py

Shared input-validation helpers used across analytics, optimization,
and backtesting. Centralizing these avoids duplicating the same
"do these weights sum to 1?" style checks in five different files.
"""

from __future__ import annotations

import numpy as np

WEIGHT_SUM_TOLERANCE = 1e-6


def validate_weights_sum_to_one(weights: np.ndarray) -> None:
    """
    Validate that portfolio weights sum to 1 (fully invested, no cash
    drag), within a small floating-point tolerance.

    Parameters
    ----------
    weights : np.ndarray
        1D array of portfolio weights.

    Raises
    ------
    ValueError
        If weights do not sum to approximately 1.
    """
    total = np.sum(weights)
    if not np.isclose(total, 1.0, atol=WEIGHT_SUM_TOLERANCE):
        raise ValueError(
            f"Portfolio weights must sum to 1.0, got {total:.6f}."
        )


def validate_weights_dimension(weights: np.ndarray, expected_length: int) -> None:
    """
    Validate that the weights vector has one entry per asset.

    Parameters
    ----------
    weights : np.ndarray
        1D array of portfolio weights.
    expected_length : int
        Number of assets the weights vector should align with (e.g.,
        the number of rows/columns in the covariance matrix).

    Raises
    ------
    ValueError
        If the weights vector length does not match `expected_length`.
    """
    if len(weights) != expected_length:
        raise ValueError(
            f"Expected {expected_length} weights (one per asset), "
            f"got {len(weights)}."
        )