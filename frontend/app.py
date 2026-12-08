"""Interactive Dash dashboard for the CS 3654 flight analytics project.

Run from the repository root with: python -m frontend.app
"""
import dash
import dash_bootstrap_components as dbc

from frontend.callbacks import register_callbacks
from frontend.layout import make_layout

app = dash.Dash(
    __name__,
    title="Flight Delay Explorer",
    external_stylesheets=[dbc.themes.FLATLY],
    suppress_callback_exceptions=False,
)
server = app.server
app.layout = make_layout()
register_callbacks(app)

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
