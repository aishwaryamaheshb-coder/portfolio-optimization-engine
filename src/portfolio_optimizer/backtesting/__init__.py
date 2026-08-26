"""
Backtesting layer.

Out-of-sample evaluation: train (estimate weights) on one historical
window, freeze those weights, and evaluate realized performance on a
disjoint, later window the optimizer never saw. Also builds comparable
Equal Weight and Market Benchmark return series so the optimized
strategy's performance can be judged against real baselines.
"""
