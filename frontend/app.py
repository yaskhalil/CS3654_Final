"""Interactive dashboard for the CS3654 flights analytics project."""
# python3 -m frontend.app
import base64
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, dash_table

from backend.models.classify import THRESHOLD

# Clean white theme, default Plotly colors
px.defaults.template = "plotly_white"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "silver" / "flights_clean.csv"
REPORTS = PROJECT_ROOT / "reports"
DBSCAN_PATH = PROJECT_ROOT / "data" / "gold" / "dbscan" / "flights_dbscan.csv"
FIGURES = PROJECT_ROOT / "backend" / "stats" / "figures"
MODEL = joblib.load(PROJECT_ROOT / "models" / "mlp.joblib")

DATA = pd.read_csv(DATA_PATH)
FILTER_CARRIERS = sorted(DATA["carrier"].unique())
FILTER_ORIGINS = sorted(DATA["origin"].unique())
FILTER_DESTS = sorted(DATA["dest"].unique())
DELAY_MIN = int(DATA["arr_delay"].min())
DELAY_MAX = int(DATA["arr_delay"].max())

# Lookups for the Predict tab
ROUTE_DISTANCE = DATA.groupby(["carrier", "origin", "dest"])["distance"].first()
DEST_FREQ = DATA["dest"].value_counts(normalize=True)
AIRLINES = DATA[["carrier", "name"]].drop_duplicates().sort_values("name")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NO_BAR = {"displayModeBar": False}


def filtered_data(carriers, origins, destinations, delay_range):
    result = DATA
    if carriers:
        result = result[result["carrier"].isin(carriers)]
    if origins:
        result = result[result["origin"].isin(origins)]
    if destinations:
        result = result[result["dest"].isin(destinations)]
    return result[result["arr_delay"].between(delay_range[0], delay_range[1])]


def empty_figure(message):
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, font={"size": 15})
    figure.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
    return figure


def style_figure(figure, height=360):
    figure.update_layout(height=height, margin={"l": 40, "r": 20, "t": 36, "b": 32},
                         font={"family": "Arial, sans-serif"}, legend_title_text="")
    return figure


def table(df):
    return dash_table.DataTable(data=df.to_dict("records"), columns=[{"name": c, "id": c} for c in df.columns],
                                style_cell={"padding": "5px", "textAlign": "left", "fontFamily": "Arial"},
                                style_header={"fontWeight": "bold"})


def image(path):
    # Read the PNG straight from the backend folder (no copy in assets/)
    return html.Img(src="data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(),
                    style={"width": "100%"})


def model_figures():
    matrix = pd.read_csv(REPORTS / "mlp_confusion_matrix.csv", index_col=0)
    matrix.index = ["Actual on time", "Actual delayed"]
    matrix.columns = ["Predicted on time", "Predicted delayed"]
    confusion = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues")

    # Only the two real classes (drop accuracy / avg rows)
    metrics = pd.read_csv(REPORTS / "mlp_metrics.csv", index_col=0).loc[["0", "1"], ["precision", "recall", "f1-score"]].round(3)
    metrics.index = ["On time", "Delayed"]

    importance = pd.read_csv(REPORTS / "mlp_importance.csv", index_col=0).iloc[:, 0].nlargest(10).sort_values()
    features = px.bar(x=importance.values, y=importance.index, orientation="h", color=importance.index,
                      labels={"x": "Importance (drop in F1)", "y": ""})
    features.update_layout(showlegend=False)
    return style_figure(confusion, 340), style_figure(features, 390), table(metrics.reset_index(names="Class"))


def dbscan_figure():
    clusters = pd.read_csv(DBSCAN_PATH)  # 20k rows, show all so every outlier is visible
    clusters["Group"] = clusters["cluster"].map(lambda c: "Outlier" if c == -1 else f"Cluster {c}")
    figure = px.scatter(clusters, x="PC1", y="PC2", color="Group", render_mode="webgl",
                        hover_data=["carrier", "origin", "dest"], color_discrete_map={"Outlier": "red"},
                        labels={"PC1": "PC1 (distance)", "PC2": "PC2 (delay)"})
    return style_figure(figure, 470)


def normality_table():
    # p-values are dropped: with 327k rows every p-value is 0
    results = pd.read_csv(REPORTS / "normality_results.csv")[["column", "stage", "skew", "ks_D", "qq_r"]].round(3)
    results.columns = ["Feature", "Data", "Skew", "KS D", "Q-Q r"]
    return table(results)


def card(title, child, subtitle=None, note=None):
    parts = [html.H3(title, className="card-title")]
    if subtitle:
        parts.append(html.P(subtitle, className="card-subtitle"))
    parts.extend(child if isinstance(child, (list, tuple)) else [child])
    if note:
        parts.append(html.P(note, className="observation"))
    return html.Div(parts, className="panel")


def field(label, control):
    return html.Div([html.Label(label), control], className="filter-field")


CONFUSION_FIG, IMPORTANCE_FIG, METRICS_TABLE = model_figures()

app = Dash(__name__, title="Flight Delay Explorer")
server = app.server

app.layout = html.Main(className="dashboard-shell", children=[
    html.Div([
        html.H1("Flight delays"),
        html.Button("How to use", id="help-open", className="help-button"),
    ], className="page-heading"),
    html.P("CS 3654 final project · NYC flights 2013."),
    html.Div("Filters change the Overview and Explore tabs. Statistics, PCA & DBSCAN and MLP show results for all flights. "
             "Use Predict to check a flight's delay risk.", id="help-text", hidden=True, className="help-text"),
    html.Div([
        field("Carrier", dcc.Dropdown(id="carrier-filter", options=FILTER_CARRIERS, multi=True, placeholder="All carriers")),
        field("Origin", dcc.Dropdown(id="origin-filter", options=FILTER_ORIGINS, multi=True, placeholder="All origins")),
        field("Destination", dcc.Dropdown(id="dest-filter", options=FILTER_DESTS, multi=True, placeholder="All destinations")),
        field("Arrival delay range · minutes", dcc.RangeSlider(id="arrival-delay-slider", min=DELAY_MIN, max=DELAY_MAX, step=5,
                                                               value=[DELAY_MIN, DELAY_MAX], marks={DELAY_MIN: str(DELAY_MIN), 0: "0", DELAY_MAX: str(DELAY_MAX)},
                                                               tooltip={"placement": "bottom"})),
    ], className="filter-panel"),
    html.Div([
        card("Flights in this view", html.Div(id="kpi-count", className="kpi-value")),
        card("Average arrival delay", html.Div(id="kpi-delay", className="kpi-value"), "minutes"),
        card("More than 15 min late", html.Div(id="kpi-late", className="kpi-value"), "of flights in this view"),
    ], className="kpi-row"),
    dcc.Tabs(id="tabs", value="overview", className="dashboard-tabs", children=[
        dcc.Tab(label="Overview", value="overview", children=[
            html.Div([card("Flights by origin", dcc.Graph(id="origin-chart", config=NO_BAR)),
                      card("Flights by destination", dcc.Graph(id="dest-chart", config=NO_BAR))], className="content-row two-columns"),
            html.Div(card("Mean arrival delay by origin", dcc.Graph(id="origin-delay-chart", config=NO_BAR),
                          note="Across all flights: EWR has the worst average delay (9.1 min) vs JFK (5.6) and LGA (5.8)."), className="content-row"),
        ]),
        dcc.Tab(label="Explore", value="explore", children=[
            html.Div([card("Arrival delay distribution", dcc.Graph(id="hist-chart", config=NO_BAR),
                           note="Most flights arrive early (median −5 min); a long tail of big delays pulls the average up to 6.9 min."),
                      card("Delay spread by carrier", dcc.Graph(id="box-chart", config=NO_BAR),
                           note="Frontier (21.9 min), AirTran (20.1) and ExpressJet (15.8) run latest; Alaska (−9.9) and Hawaiian (−6.9) arrive early.")],
                     className="content-row two-columns"),
            html.Div(card("Departure delay vs. arrival delay", dcc.Graph(id="scatter-chart", config=NO_BAR),
                          note="Strongly linked (r = 0.91): flights that leave late rarely make up the time."), className="content-row"),
        ]),
        dcc.Tab(label="Statistics", value="statistics", children=[
            html.Div(card("Normality test results", normality_table(),
                          note="p-values are 0 for every test because n = 327k, so we compare skew, KS D and Q-Q r instead."), className="content-row"),
            html.Div([card("Q–Q plots", image(FIGURES / "normality_qq_slide.png"), "Points on the line = normal."),
                      card("KS plot", image(FIGURES / "normality_ks_slide.png"), "Data ECDF vs normal CDF.",
                           note="After log, air time is close to normal (D = 0.05); arrival delay is not (D = 0.20, two humps).")],
                     className="content-row two-columns"),
        ]),
        dcc.Tab(label="PCA & DBSCAN", value="models", children=[
            html.Div(card("DBSCAN clusters on the first two PCs", dcc.Graph(figure=dbscan_figure(), config=NO_BAR),
                          "PCA keeps 4 PCs (90% of variance): PC1 is mostly distance, PC2 is mostly delay.",
                          note="One main cluster, Hawaii routes form their own clusters, and 0.14% of flights are outliers averaging 87 min late."),
                     className="content-row"),
        ]),
        dcc.Tab(label="MLP results", value="mlp", children=[
            html.Div([card("Confusion matrix", dcc.Graph(figure=CONFUSION_FIG, config=NO_BAR),
                           note="Catches about 62% of delays, but about 6 in 10 delay alerts are false alarms."),
                      card("Classification metrics", METRICS_TABLE, f"Flagged as delayed when risk > {THRESHOLD:.0%}.")],
                     className="content-row two-columns"),
            html.Div(card("Top features", dcc.Graph(figure=IMPORTANCE_FIG, config=NO_BAR), "Permutation importance, drop in F1.",
                          note="Season and time of day matter most; airline is next."), className="content-row"),
        ]),
        dcc.Tab(label="Predict", value="predict", children=[
            html.Div([
                field("Airline", dcc.Dropdown(id="p-carrier", options=[{"label": n, "value": c} for c, n in AIRLINES.values], value="UA", clearable=False)),
                field("From", dcc.Dropdown(id="p-origin", options=FILTER_ORIGINS, value="EWR", clearable=False)),
                field("To", dcc.Dropdown(id="p-dest", clearable=False)),
                field("Month", dcc.Dropdown(id="p-month", options=[{"label": m, "value": i + 1} for i, m in enumerate(MONTHS)], value=7, clearable=False)),
                field("Day", dcc.Dropdown(id="p-day", options=[{"label": d, "value": i} for i, d in enumerate(DAYS)], value=4, clearable=False)),
                field("Departure hour", dcc.Slider(id="p-hour", min=5, max=23, step=1, value=17, marks={h: str(h) for h in range(5, 24, 3)})),
            ], className="filter-panel content-row"),
            html.Div(card("Prediction", html.Div(id="p-result", className="kpi-value"),
                          note=f"Flags a flight as likely delayed when its risk is above {THRESHOLD:.0%}, the cutoff that gave the best F1."),
                     className="content-row"),
        ]),
    ]),
])


@app.callback(Output("help-text", "hidden"), Input("help-open", "n_clicks"), State("help-text", "hidden"), prevent_initial_call=True)
def toggle_help(_clicks, hidden):
    return not hidden


@app.callback(Output("kpi-count", "children"), Output("kpi-delay", "children"), Output("kpi-late", "children"),
              Input("carrier-filter", "value"), Input("origin-filter", "value"), Input("dest-filter", "value"), Input("arrival-delay-slider", "value"))
def update_kpis(carriers, origins, destinations, delay_range):
    view = filtered_data(carriers, origins, destinations, delay_range)
    if view.empty:
        return "0", "—", "—"
    late_share = (view["arr_delay"] > 15).mean() * 100
    return f"{len(view):,}", f"{view['arr_delay'].mean():.1f}", f"{late_share:.1f}%"


@app.callback(Output("origin-chart", "figure"), Output("dest-chart", "figure"), Output("origin-delay-chart", "figure"),
              Output("hist-chart", "figure"), Output("box-chart", "figure"), Output("scatter-chart", "figure"),
              Input("carrier-filter", "value"), Input("origin-filter", "value"), Input("dest-filter", "value"), Input("arrival-delay-slider", "value"))
def update_charts(carriers, origins, destinations, delay_range):
    view = filtered_data(carriers, origins, destinations, delay_range)
    if view.empty:
        return (empty_figure("No flights match these filters."),) * 6
    origin_counts = view["origin"].value_counts().sort_values().rename_axis("Origin").reset_index(name="Flights")
    dest_counts = view["dest"].value_counts().sort_values().tail(18).rename_axis("Destination").reset_index(name="Flights")
    origin_means = view.groupby("origin", as_index=False)["arr_delay"].mean().sort_values("arr_delay")
    origins_fig = px.bar(origin_counts, x="Flights", y="Origin", orientation="h", color="Origin")
    dest_fig = px.bar(dest_counts, x="Flights", y="Destination", orientation="h", color="Destination", title="Top destinations in view")
    origin_delay_fig = px.bar(origin_means, x="origin", y="arr_delay", color="origin", labels={"origin": "Origin", "arr_delay": "Mean arrival delay · min"})
    plot_view = view.sample(min(12000, len(view)), random_state=42)
    hist_fig = px.histogram(plot_view, x="arr_delay", nbins=100, color="origin", labels={"arr_delay": "Arrival delay · min", "origin": "Origin"})
    hist_fig.update_xaxes(range=[-60, 180])  # long tail squashes the plot otherwise
    box_fig = px.box(plot_view, x="carrier", y="arr_delay", color="carrier", points=False, labels={"carrier": "Carrier", "arr_delay": "Arrival delay · min"})
    scatter_fig = px.scatter(plot_view, x="dep_delay", y="arr_delay", color="origin", render_mode="webgl",
                             labels={"dep_delay": "Departure delay · min", "arr_delay": "Arrival delay · min", "origin": "Origin"}, title="Each point is one flight")
    for figure in (origins_fig, dest_fig, origin_delay_fig, hist_fig, box_fig):
        style_figure(figure, 390)
    for figure in (origins_fig, dest_fig, origin_delay_fig, box_fig):
        figure.update_layout(showlegend=False)  # colors already labeled on the axis
    style_figure(scatter_fig, 460)
    return origins_fig, dest_fig, origin_delay_fig, hist_fig, box_fig, scatter_fig


# "To" only lists airports that airline actually flies to from that origin
@app.callback(Output("p-dest", "options"), Output("p-dest", "value"),
              Input("p-carrier", "value"), Input("p-origin", "value"))
def route_options(carrier, origin):
    dests = sorted(DATA.loc[(DATA["carrier"] == carrier) & (DATA["origin"] == origin), "dest"].unique())
    return dests, dests[0] if dests else None


@app.callback(Output("p-result", "children"),
              Input("p-carrier", "value"), Input("p-origin", "value"), Input("p-dest", "value"),
              Input("p-month", "value"), Input("p-day", "value"), Input("p-hour", "value"))
def predict(carrier, origin, dest, month, day, hour):
    if (carrier, origin, dest) not in ROUTE_DISTANCE.index:
        return "This airline doesn't fly that route."
    # Build one OBT-style row with the same encodings as the backend
    row = {"distance": np.log1p(ROUTE_DISTANCE[(carrier, origin, dest)]), "dest_freq": DEST_FREQ[dest],
           f"carrier_{carrier}": 1, f"origin_{origin}": 1}
    for name, value, period in [("hour", hour, 24), ("day_of_week", day, 7), ("month", month - 1, 12)]:
        row[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        row[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    X = pd.DataFrame([row]).reindex(columns=MODEL.feature_names_in_, fill_value=0)  # other one-hots = 0
    risk = MODEL.predict_proba(X)[0, 1]
    verdict = "Likely delayed" if risk > THRESHOLD else "Likely on time"
    return f"{verdict} · {risk:.0%} delay risk (average flight: 24%)"


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
