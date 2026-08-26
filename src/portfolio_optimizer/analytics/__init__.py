"""
Analytics layer.

Pure financial computation: turning price data into returns, risk
statistics, and performance metrics. This package has no knowledge of
data acquisition (data_layer) or optimization — it only transforms
DataFrames into other DataFrames/Series/scalars via well-defined math.
"""