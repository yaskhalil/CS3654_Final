"""Dash component tree for the flight analytics dashboard."""
import dash_bootstrap_components as dbc
from dash import dcc, html

from frontend.data import DATA, NUMERIC_COLUMNS, CATEGORICAL_COLUMNS

DELAY_MIN = int(DATA.arr_delay.min())
DELAY_MAX = int(DATA.arr_delay.max())
ANALYSES = ["Autocorrelation", "Regression", "ROC curves", "Confusion matrix", "PCA variance",
            "Cluster scatter", "Classification", "Similarity", "Statistical tests", "Data split",
            "Outlier analysis", "VIF", "Covariance", "Origin distance"]
CHARTS = [
    ("line", "Line / regression fit"), ("bar_group", "Grouped bar"), ("bar_stack", "Stacked bar"),
    ("count", "Count plot"), ("pie", "Pie chart"), ("hist_kde", "Histogram with KDE"),
    ("density", "Density plot"), ("pair", "Pair plot"), ("corr", "Correlation heatmap"),
    ("qq", "Normal Q–Q plot"), ("box", "Box plot"), ("violin", "Violin plot"),
    ("area", "Area plot"), ("joint", "Joint KDE + scatter"), ("3d", "3D scatter"),
    ("contour", "Contour plot"),
]


def card(title, body, subtitle=None):
    return dbc.Card([dbc.CardHeader(title), dbc.CardBody(([html.P(subtitle, className="text-secondary small")] if subtitle else []) + [body])], className="shadow-sm h-100")


def select(label, component):
    return html.Div([html.Label(label, className="form-label small fw-semibold"), component], className="mb-3")


def make_layout():
    nav = dbc.Navbar(dbc.Container([
        dbc.NavbarBrand("✈ FlightLab", className="fw-bold"),
        dbc.Badge("CS 3654 · 2013 NYC flights", color="info", pill=True),
        dbc.DropdownMenu(label="Jump to", color="primary", size="sm", children=[
            dbc.DropdownMenuItem("Overview", id="jump-overview"), dbc.DropdownMenuItem("Explore", id="jump-explore"),
            dbc.DropdownMenuItem("Phase 2", id="jump-analytics")]),
    ], fluid=True), color="dark", dark=True, className="mb-4 rounded")

    filters = dbc.Card(dbc.CardBody([
        dbc.Row([
            dbc.Col(select("Carrier", dbc.Select(id="filter-carrier", options=[{"label": "All carriers", "value": "ALL"}] + [{"label": x, "value": x} for x in sorted(DATA.carrier.unique())], value="ALL")), md=2),
            dbc.Col(select("Origin", dbc.Select(id="filter-origin", options=[{"label": "All origins", "value": "ALL"}] + [{"label": x, "value": x} for x in sorted(DATA.origin.unique())], value="ALL")), md=2),
            dbc.Col(select("Destination", dbc.Select(id="filter-dest", options=[{"label": "All destinations", "value": "ALL"}] + [{"label": x, "value": x} for x in sorted(DATA.dest.unique())], value="ALL")), md=2),
            dbc.Col([html.Label("Arrival delay · minutes", className="form-label small fw-semibold"),
                     dcc.RangeSlider(id="delay-range", min=DELAY_MIN, max=DELAY_MAX, step=5, value=[DELAY_MIN, DELAY_MAX],
                                     marks={DELAY_MIN: str(DELAY_MIN), 0: "0", DELAY_MAX: str(DELAY_MAX)}, tooltip={"placement": "bottom", "always_visible": False})], md=6),
        ], align="center"),
        dbc.Row(dbc.Col(dbc.Checklist(id="sample-options", options=[{"label": "Limit exploration charts to 4,000 sampled flights (turn off for up to 25,000)", "value": "sample"}], value=["sample"], switch=True), className="pt-2")),
    ]), className="shadow-sm mb-4")

    overview = dbc.Container([
        dbc.Row([
            dbc.Col(card("Flights in view", html.H3(id="kpi-count", className="mb-0")), md=4),
            dbc.Col(card("Mean arrival delay", html.H3(id="kpi-delay", className="mb-0"), "minutes"), md=4),
            dbc.Col(card("Over 15 minutes late", html.H3(id="kpi-late", className="mb-0"), "share of filtered flights"), md=4),
        ], className="g-3 mb-3"),
        dbc.Row(dbc.Col(card("NYC flights tell a story", dbc.Spinner(dcc.Graph(id="story-graph", config={"displayModeBar": False})),
                             "Daily delay trend, carrier volume, origin spread, and departure/arrival relationship."), className="mb-3")),
        dbc.Row(dbc.Col(card("Data snapshot", html.Div(id="overview-table")), className="mb-3")),
    ], fluid=True, className="py-3")

    explore_controls = dbc.Card(dbc.CardBody([
        dbc.Row([
            dbc.Col(select("Chart style", dbc.Select(id="chart-kind", options=[{"label": label, "value": value} for value, label in CHARTS], value="line")), md=3),
            dbc.Col(select("X / category", dbc.Select(id="feature-x", options=[{"label": c, "value": c} for c in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["date" if "date" not in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS else "time_hour"]], value="dep_delay")), md=3),
            dbc.Col(select("Y / measure", dbc.Select(id="feature-y", options=[{"label": c, "value": c} for c in NUMERIC_COLUMNS], value="arr_delay")), md=3),
            dbc.Col(select("Color / comparison", dbc.Select(id="feature-color", options=[{"label": c, "value": c} for c in CATEGORICAL_COLUMNS], value="origin")), md=3),
        ]),
        dbc.Button("Download filtered flights", id="download-btn", color="primary", outline=True, size="sm", className="me-2"),
        dcc.Download(id="filtered-download"),
        dbc.Tooltip("Download the rows matching the carrier, route and arrival-delay filters.", target="download-btn", placement="right"),
        dbc.Badge("Interactive · updates as controls change", color="success", pill=True),
    ]), className="shadow-sm mb-3")
    explore = dbc.Container([
        explore_controls,
        dbc.Row(dbc.Col(card("Feature visualization", dbc.Spinner(dcc.Graph(id="explore-graph")), html.Div(id="explore-observation", className="observation mt-2")), className="mb-3")),
        dbc.Row(dbc.Col(card("Summary table · current filtered view", html.Div(id="explore-table")))),
    ], fluid=True, className="py-3")

    analytics = dbc.Container([
        dbc.Card(dbc.CardBody([
            dbc.Row([
                dbc.Col(select("Phase 2 result", dbc.Select(id="analysis-kind", options=[{"label": x, "value": x} for x in ANALYSES], value="Autocorrelation")), md=4),
                dbc.Col(select("Classifier / regression model", dbc.Select(id="analysis-model", options=[{"label": x.replace("_", " ").title(), "value": x} for x in ["knn", "decision_tree", "naive_bayes", "lda", "lasso", "ridge", "elastic_net"]], value="knn")), md=4, id="analysis-model-wrap"),
                dbc.Col(select("Cluster algorithm", dbc.RadioItems(id="cluster-method", options=[{"label": "K-means", "value": "kmeans"}, {"label": "GMM", "value": "gmm"}], value="kmeans", inline=True)), md=4, id="cluster-method-wrap"),
            ]),
            dbc.Row([
                dbc.Col(select("Cluster X", dbc.Select(id="cluster-x", options=[{"label": c, "value": c} for c in NUMERIC_COLUMNS], value="distance")), md=3, id="cluster-x-wrap"),
                dbc.Col(select("Cluster Y", dbc.Select(id="cluster-y", options=[{"label": c, "value": c} for c in NUMERIC_COLUMNS], value="arr_delay")), md=3, id="cluster-y-wrap"),
                dbc.Col(html.Div([dbc.Button("Download result report", id="report-download-btn", color="secondary", outline=True, size="sm"),
                                  dcc.Download(id="report-download")], className="pt-4"), md=3),
            ]),
        ]), className="shadow-sm mb-3"),
        dbc.Row(dbc.Col(card("Phase 2 analysis", dbc.Spinner(dcc.Graph(id="analysis-graph")), html.Div(id="analysis-observation", className="observation mt-2")), className="mb-3")),
        dbc.Row(dbc.Col(card("Report data", html.Div(id="analysis-table")))),
    ], fluid=True, className="py-3")

    return html.Div([
        nav,
        dbc.Container([
            html.H1("Flight Delay Explorer", className="display-5 fw-bold"),
            html.P("Explore 2013 New York flights and interact with the Phase 2 analytics.", className="lead text-secondary"),
            filters,
            dbc.Tabs(id="dashboard-tabs", active_tab="tab-overview", children=[
                dbc.Tab(overview, label="Overview", tab_id="tab-overview"),
                dbc.Tab(explore, label="Explore", tab_id="tab-explore"),
                dbc.Tab(analytics, label="Phase 2 analytics", tab_id="tab-analytics"),
            ], className="mb-2"),
            html.Footer("Observations update with the selected view. Reported model scores use the saved Phase 2 evaluation split.", className="text-secondary small py-4"),
        ], fluid=True, className="px-lg-4"),
    ], className="app-background")
