"""
Streamlit presentation layer.

Contains the dashboard entry point (streamlit_app.py, added in a later
milestone) and reusable rendering components (components/). This layer
depends on portfolio_optimizer but is never depended on BY it — the
engine must remain fully usable headlessly, without Streamlit or
Plotly installed.
"""
