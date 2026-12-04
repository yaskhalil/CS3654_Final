"""Interactive dashboard for the CS3654 flights analytics project."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, dash_table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "silver" / "flights_clean.csv"
REPORTS = PROJECT_ROOT / "reports"
PCA_PATH = PROJECT_ROOT / "data" / "gold" / "pca" / "flights_pca.csv"
DBSCAN_PATH = PROJECT_ROOT / "data" / "gold" / "dbscan" / "flights_dbscan.csv"
QQ_IMAGE = PROJECT_ROOT / "backend" / "stats" / "figures" / "normality_qq_slide.png"
CHART_COLORS = ["#4C6A82"]

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Flight data was not found at {DATA_PATH}. Run the backend data pipeline first."
    )

DATA = pd.read_csv(DATA_PATH, low_memory=False)
for _column in ("arr_delay", "dep_delay", "distance", "air_time", "dep_time", "sched_dep_time", "sched_arr_time"):
    if _column in DATA:
        DATA[_column] = pd.to_numeric(DATA[_column], errors="coerce")
if "time_hour" in DATA:
    DATA["time_hour"] = pd.to_datetime(DATA["time_hour"], errors="coerce")

DATA = DATA.dropna(subset=["arr_delay"]).copy()
DATA["carrier"] = DATA["carrier"].astype(str)
DATA["origin"] = DATA["origin"].astype(str)
DATA["dest"] = DATA["dest"].astype(str)
FILTER_CARRIERS = sorted(DATA["carrier"].dropna().unique())
FILTER_ORIGINS = sorted(DATA["origin"].dropna().unique())
FILTER_DESTS = sorted(DATA["dest"].dropna().unique())
DELAY_MIN = int(DATA["arr_delay"].quantile(.005))
DELAY_MAX = int(DATA["arr_delay"].quantile(.995))
DELAY_MIN = min(DELAY_MIN, -30)
DELAY_MAX = max(DELAY_MAX, 60)

def report_table(path: Path, *, index_col: int | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, index_col=index_col)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None


def filtered_data(carriers: list[str] | None, origins: list[str] | None, destinations: list[str] | None,
                  delay_range: list[float] | None) -> pd.DataFrame:
    result = DATA
    if carriers:
        result = result[result["carrier"].isin(carriers)]
    if origins:
        result = result[result["origin"].isin(origins)]
    if destinations:
        result = result[result["dest"].isin(destinations)]
    if delay_range and "arr_delay" in result:
        result = result[result["arr_delay"].between(delay_range[0], delay_range[1])]
    return result


def empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, font={"size": 15, "color": "#607084"})
    figure.update_layout(template="plotly_white", xaxis={"visible": False}, yaxis={"visible": False})
    return figure


def style_figure(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        template="plotly_white", height=height, margin={"l": 40, "r": 20, "t": 36, "b": 32},
        paper_bgcolor="white", plot_bgcolor="white", font={"family": "Arial, sans-serif", "color": "#333333"},
        legend_title_text="",
    )
    figure.update_xaxes(showgrid=True, gridcolor="#e5e5e5", zerolinecolor="#999999", linecolor="#bbbbbb")
    figure.update_yaxes(showgrid=True, gridcolor="#e5e5e5", zerolinecolor="#999999", linecolor="#bbbbbb")
    figure.update_traces(opacity=1)
    return figure


def load_model_artifacts() -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    matrix = report_table(REPORTS / "mlp_confusion_matrix.csv", index_col=0)
    metrics = report_table(REPORTS / "mlp_metrics.csv", index_col=0)
    importance = report_table(REPORTS / "mlp_importance.csv", index_col=0)
    return matrix, metrics, importance


def make_metrics_table(metrics: pd.DataFrame | None):
    if metrics is None:
        return html.P("MLP metrics are not available.")
    table = metrics.copy().reset_index(names="class")
    table = table.rename(columns={"index": "class", "precision": "Precision", "recall": "Recall", "f1-score": "F1 score", "support": "Flights"})
    for column in ("Precision", "Recall", "F1 score"):
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce").map(lambda value: "—" if pd.isna(value) else f"{value:.3f}")
    if "Flights" in table:
        table["Flights"] = pd.to_numeric(table["Flights"], errors="coerce").map(lambda value: "—" if pd.isna(value) else f"{value:,.0f}")
    return dash_table.DataTable(data=table.to_dict("records"),
                                columns=[{"name": c, "id": c} for c in table.columns], page_size=10)


def model_figures():
    matrix, metrics, importance = load_model_artifacts()
    if matrix is not None:
        matrix.index = matrix.index.astype(str)
        values = matrix.apply(pd.to_numeric, errors="coerce").fillna(0)
        maximum = max(float(values.to_numpy().max()), 1)
        confusion = go.Figure(go.Heatmap(
            z=values.to_numpy(), x=values.columns, y=values.index,
            text=values.astype(int).astype(str).to_numpy(), texttemplate="%{text}",
            zmin=0, zmax=maximum,
            colorscale=[[0, "#F1F5F9"], [0.34, "#F1F5F9"], [0.34, "#60A5FA"],
                        [0.67, "#60A5FA"], [0.67, "#1D4ED8"], [1, "#1D4ED8"]],
            colorbar={"title": "Flights"},
        ))
        confusion.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
        confusion.update_xaxes(side="bottom")
        style_figure(confusion, 340)
    else:
        confusion = empty_figure("Confusion matrix has not been generated yet.")
    if importance is not None and not importance.empty:
        importance = importance.reset_index()
        importance.columns = ["Feature", "Importance"]
        importance["Importance"] = pd.to_numeric(importance["Importance"], errors="coerce")
        importance = importance.dropna().sort_values("Importance").tail(12)
        feature_fig = px.bar(importance, x="Importance", y="Feature", orientation="h", color="Feature",
                             color_discrete_sequence=CHART_COLORS)
        feature_fig.update_layout(showlegend=False)
        style_figure(feature_fig, 390)
    else:
        feature_fig = empty_figure("Top feature results have not been generated yet.")
    return confusion, feature_fig, make_metrics_table(metrics)


def pca_figure():
    if not PCA_PATH.exists():
        return empty_figure("Run backend/models/pca.py to create the PCA results.")
    pca = pd.read_csv(PCA_PATH)
    if not {"PC1", "PC2"}.issubset(pca.columns):
        return empty_figure("The PCA file does not contain PC1 and PC2 columns.")
    pca = pca.sample(min(8000, len(pca)), random_state=42) if len(pca) > 8000 else pca
    figure = px.scatter(pca, x="PC1", y="PC2", color="carrier" if "carrier" in pca else None,
                        color_discrete_sequence=CHART_COLORS,
                        hover_data=[c for c in ("origin", "dest", "id") if c in pca],
                        title="Flights projected onto the first two principal components", render_mode="webgl")
    return style_figure(figure, 470)


def dbscan_figure():
    if not DBSCAN_PATH.exists():
        return empty_figure("Run backend/models/dbscan.py to create the DBSCAN results.")
    clusters = pd.read_csv(DBSCAN_PATH)
    if not {"PC1", "PC2", "cluster"}.issubset(clusters.columns):
        return empty_figure("The DBSCAN file needs PC1, PC2, and cluster columns.")
    clusters = clusters.sample(min(8000, len(clusters)), random_state=42) if len(clusters) > 8000 else clusters
    clusters["cluster_label"] = clusters["cluster"].map(lambda value: "Noise / outlier" if int(value) == -1 else f"Cluster {int(value)}")
    figure = px.scatter(clusters, x="PC1", y="PC2", color="cluster_label", hover_data=[c for c in ("origin", "dest", "id") if c in clusters],
                        title="DBSCAN clusters in PCA space", render_mode="webgl",
                        color_discrete_sequence=CHART_COLORS)
    return style_figure(figure, 470)


def make_normality_panel():
    results = report_table(REPORTS / "normality_results.csv")
    if results is None:
        return html.P("Normality results are not available."), html.P()
    display = results.copy()
    for column in ("skew", "kurtosis", "ks_D", "ks_p", "k2_p", "qq_r"):
        if column in display:
            display[column] = pd.to_numeric(display[column], errors="coerce").map(lambda value: "—" if pd.isna(value) else f"{value:.3g}")
    display = display.rename(columns={"column": "Measure", "stage": "Data", "skew": "Skew", "kurtosis": "Kurtosis", "ks_D": "KS D", "ks_p": "KS p-value", "k2_p": "D’Agostino p-value", "qq_r": "Q–Q r"})
    table = dash_table.DataTable(
        data=display.to_dict("records"), columns=[{"name": str(c), "id": str(c)} for c in display.columns],
        page_size=12, sort_action="native", style_table={"overflowX": "auto"},
        style_header={"fontWeight": "bold"},
        style_cell={"padding": "5px", "textAlign": "left", "fontFamily": "Arial", "color": "black"},
    )
    note = html.P("Read p-values with the skew values and Q-Q plots.")
    if QQ_IMAGE.exists():
        image = html.Img(src="/assets/normality_qq_slide.png", className="qq-image", alt="Q-Q plots for transformed air time and arrival delay")
    else:
        image = html.P("The saved Q–Q image is not available yet.", className="muted-note")
    return html.Div([table, note]), image


def card(title: str, child, subtitle: str | None = None):
    parts = [html.H3(title, className="card-title")]
    if subtitle:
        parts.append(html.P(subtitle, className="card-subtitle"))
    if isinstance(child, (list, tuple)):
        parts.extend(child)
    else:
        parts.append(child)
    return html.Div(parts, className="panel")


def dropdown_options(values):
    return [{"label": str(value), "value": str(value)} for value in values]


NORMALITY_TABLE, NORMALITY_IMAGE = make_normality_panel()
CONFUSION_FIG, IMPORTANCE_FIG, METRICS_TABLE = model_figures()
PCA_FIG = pca_figure()
DBSCAN_FIG = dbscan_figure()

app = Dash(__name__, title="Flight Delay Explorer")
server = app.server

app.layout = html.Main(className="dashboard-shell", children=[
    html.Div([
        html.H1("Flight delays"),
        html.Button("How to use", id="help-open", className="help-button"),
    ], className="page-heading"),
    html.P("CS 3654 final project."),
    html.Div("Choose filters to explore the flight data. The charts update when you change them.", id="help-text", hidden=True, className="help-text"),
    html.Div([
        html.Div([html.Label("Carrier"), dcc.Dropdown(id="carrier-filter", options=dropdown_options(FILTER_CARRIERS), multi=True, placeholder="All carriers", className="filter-select")], className="filter-field"),
        html.Div([html.Label("Origin"), dcc.Dropdown(id="origin-filter", options=dropdown_options(FILTER_ORIGINS), multi=True, placeholder="All origins", className="filter-select")], className="filter-field"),
        html.Div([html.Label("Destination"), dcc.Dropdown(id="dest-filter", options=dropdown_options(FILTER_DESTS), multi=True, placeholder="All destinations", className="filter-select")], className="filter-field"),
        html.Div([html.Label("Arrival delay range · minutes"), dcc.RangeSlider(id="arrival-delay-slider", min=DELAY_MIN, max=DELAY_MAX, step=5, value=[max(DELAY_MIN, -30), min(DELAY_MAX, 60)], marks={DELAY_MIN: str(DELAY_MIN), 0: "0", DELAY_MAX: str(DELAY_MAX)}, tooltip={"placement": "bottom", "always_visible": False})], className="filter-field delay-filter"),
    ], className="filter-panel"),
    html.Div([
        card("Flights in this view", html.Div(id="kpi-count", className="kpi-value")),
        card("Average arrival delay", html.Div(id="kpi-delay", className="kpi-value"), "minutes"),
        card("More than 15 min late", html.Div(id="kpi-late", className="kpi-value"), "of flights in this view"),
    ], className="kpi-row"),
    dcc.Tabs(id="tabs", value="overview", className="dashboard-tabs", children=[
        dcc.Tab(label="Overview", value="overview", className="tab", selected_className="tab-selected", children=[
            html.Div([card("Flights by origin", dcc.Graph(id="origin-chart", config={"displayModeBar": False})), card("Flights by destination", dcc.Graph(id="dest-chart", config={"displayModeBar": False}))], className="content-row two-columns"),
            html.Div(card("Mean arrival delay by origin", dcc.Graph(id="origin-delay-chart", config={"displayModeBar": False})), className="content-row"),
        ]),
        dcc.Tab(label="Explore", value="explore", className="tab", selected_className="tab-selected", children=[
            html.Div([card("Arrival delay distribution", dcc.Graph(id="hist-chart", config={"displayModeBar": False})), card("Delay spread by carrier", dcc.Graph(id="box-chart", config={"displayModeBar": False}))], className="content-row two-columns"),
            html.Div(card("Departure delay vs. arrival delay", dcc.Graph(id="scatter-chart", config={"displayModeBar": False})), className="content-row"),
        ]),
        dcc.Tab(label="Statistics", value="statistics", className="tab", selected_className="tab-selected", children=[
            html.Div(card("Normality test results", NORMALITY_TABLE), className="content-row"),
            html.Div(card("Q–Q plots", NORMALITY_IMAGE, "Points close to the reference line are more consistent with a normal distribution."), className="content-row"),
        ]),
        dcc.Tab(label="PCA & DBSCAN", value="models", className="tab", selected_className="tab-selected", children=[
            html.Div(card("PCA projection", dcc.Graph(figure=PCA_FIG, config={"displayModeBar": False}), "Each point is a flight, projected onto the first two principal components."), className="content-row"),
            html.Div(card("DBSCAN clusters and outliers", dcc.Graph(figure=DBSCAN_FIG, config={"displayModeBar": False}), "Noise points are labeled as outliers."), className="content-row"),
        ]),
        dcc.Tab(label="MLP results", value="mlp", className="tab", selected_className="tab-selected", children=[
            html.Div([card("Confusion matrix", dcc.Graph(figure=CONFUSION_FIG, config={"displayModeBar": False})), card("Classification metrics", METRICS_TABLE)], className="content-row two-columns"),
            html.Div(card("Top features", dcc.Graph(figure=IMPORTANCE_FIG, config={"displayModeBar": False}), "Permutation importance, ranked by contribution to F1."), className="content-row"),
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
        empty = empty_figure("No flights match these filters.")
        return (empty,) * 6
    origin_counts = view["origin"].value_counts().sort_values().rename_axis("Origin").reset_index(name="Flights")
    dest_counts = view["dest"].value_counts().sort_values().tail(18).rename_axis("Destination").reset_index(name="Flights")
    origin_means = view.groupby("origin", as_index=False)["arr_delay"].mean().sort_values("arr_delay")
    palette = CHART_COLORS
    origins_fig = px.bar(origin_counts, x="Flights", y="Origin", orientation="h", color="Origin", color_discrete_sequence=palette, title="Filtered flights")
    origins_fig.update_layout(showlegend=False)
    dest_fig = px.bar(dest_counts, x="Flights", y="Destination", orientation="h", color="Destination", color_discrete_sequence=palette, title="Top destinations in view")
    dest_fig.update_layout(showlegend=False)
    origin_delay_fig = px.bar(origin_means, x="origin", y="arr_delay", color="origin", color_discrete_sequence=palette, labels={"origin": "Origin", "arr_delay": "Mean arrival delay · min"}, title="Mean arrival delay")
    origin_delay_fig.update_layout(showlegend=False)
    plot_view = view.sample(min(12000, len(view)), random_state=42) if len(view) > 12000 else view
    hist_fig = px.histogram(plot_view, x="arr_delay", nbins=50, color_discrete_sequence=["#2563EB"], labels={"arr_delay": "Arrival delay · min"}, title="Arrival delay")
    box_fig = px.box(plot_view, x="carrier", y="arr_delay", points=False, color="carrier", color_discrete_sequence=palette, labels={"carrier": "Carrier", "arr_delay": "Arrival delay · min"}, title="Arrival delay by carrier")
    box_fig.update_layout(showlegend=False)
    scatter_view = plot_view.dropna(subset=["dep_delay", "arr_delay"])
    scatter_fig = px.scatter(scatter_view, x="dep_delay", y="arr_delay", render_mode="webgl", color="carrier", color_discrete_sequence=palette, labels={"dep_delay": "Departure delay · min", "arr_delay": "Arrival delay · min"}, title="Each point is one flight")
    for figure in (origins_fig, dest_fig, origin_delay_fig, hist_fig, box_fig):
        style_figure(figure, 390)
    style_figure(scatter_fig, 460)
    return origins_fig, dest_fig, origin_delay_fig, hist_fig, box_fig, scatter_fig


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
