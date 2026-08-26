"""
Optimization layer.

Convex optimization (via CVXPY) that turns expected returns and a
covariance matrix into optimal portfolio weights, subject to
constraints (budget, no-short-selling, max allocation).
"""