"""Interactive callbacks for flight slicing, chart controls and result reports."""
import pandas as pd
from dash import Input, Output, State, ctx, dcc, html
from tabulate import tabulate

from frontend.data import DATA, nice, report
from frontend.figures import analytics_figure, grouped_exploration, story_figure


def filtered_flights(carrier, origin, destination, delay_range):
    view = DATA
    if carrier and carrier != "ALL":
        view = view[view.carrier == carrier]
    if origin and origin != "ALL":
        view = view[view.origin == origin]
    if destination and destination != "ALL":
        view = view[view.dest == destination]
    if delay_range and len(delay_range) == 2:
        view = view[view.arr_delay.between(delay_range[0], delay_range[1])]
    return view


def text_table(df, limit=15):
    if df is None or df.empty:
        return html.P("No report rows are available.", className="text-secondary")
    shown = df.head(limit).copy()
    for col in shown:
        shown[col] = shown[col].map(nice)
    return html.Pre(tabulate(shown, headers="keys", tablefmt="github", showindex=False), className="summary-table")


def summary_frame(view):
    numeric = [c for c in ["dep_delay", "arr_delay", "air_time", "distance"] if c in view]
    summary = view[numeric].agg(["mean", "median", "std", "min", "max"]).T.reset_index(names="Feature")
    return summary.round(2)


def report_frame(analysis):
    mapping = {
        "Autocorrelation": "acf", "Regression": "regression_scores", "ROC curves": "evaluation",
        "Confusion matrix": "evaluation", "PCA variance": "pca", "Cluster scatter": "clusters",
        "Classification": "classifiers", "Similarity": "correlation", "Statistical tests": "tests",
        "Data split": "split", "Outlier analysis": "outliers", "VIF": "vif",
        "Covariance": "covariance", "Origin distance": "distances",
    }
    key = mapping.get(analysis)
    return report(key) if key else pd.DataFrame()


def register_callbacks(app):
    filters = [Input("filter-carrier", "value"), Input("filter-origin", "value"),
               Input("filter-dest", "value"), Input("delay-range", "value")]

    @app.callback(Output("dashboard-tabs", "active_tab"), Input("jump-overview", "n_clicks"),
                  Input("jump-explore", "n_clicks"), Input("jump-analytics", "n_clicks"),
                  prevent_initial_call=True)
    def jump_tab(_overview, _explore, _analytics):
        return {"jump-overview": "tab-overview", "jump-explore": "tab-explore",
                "jump-analytics": "tab-analytics"}.get(ctx.triggered_id, "tab-overview")

    @app.callback(Output("kpi-count", "children"), Output("kpi-delay", "children"), Output("kpi-late", "children"),
                  Output("story-graph", "figure"), Output("overview-table", "children"), *filters)
    def update_overview(carrier, origin, destination, delay_range):
        view = filtered_flights(carrier, origin, destination, delay_range)
        if view.empty:
            return "0", "—", "—", story_figure(view), html.P("No rows match the filters.")
        late = (view.arr_delay > 15).mean() * 100
        table_df = pd.DataFrame({"Measure": ["Flights", "Mean arrival delay (min)", "Median arrival delay (min)", "Delayed > 15 min", "Origins", "Carriers"],
                                 "Value": [f"{len(view):,}", f"{view.arr_delay.mean():.2f}", f"{view.arr_delay.median():.2f}", f"{late:.2f}%", view.origin.nunique(), view.carrier.nunique()]})
        return f"{len(view):,}", f"{view.arr_delay.mean():.2f}", f"{late:.2f}%", story_figure(view), text_table(table_df)

    @app.callback(Output("explore-graph", "figure"), Output("explore-observation", "children"),
                  Output("explore-table", "children"), *filters,
                  Input("feature-x", "value"), Input("feature-y", "value"),
                  Input("feature-color", "value"), Input("chart-kind", "value"), Input("sample-options", "value"))
    def update_exploration(carrier, origin, destination, delay_range, x, y, category, kind, sample_options):
        view = filtered_flights(carrier, origin, destination, delay_range)
        chart_limit = 4_000 if "sample" in (sample_options or []) else 25_000
        figure, observation = grouped_exploration(view, x or "arr_delay", y or "dep_delay", category or "origin", kind or "line", chart_limit)
        if view.empty:
            return figure, observation, html.P("No rows match the current filters.")
        return figure, observation, text_table(summary_frame(view))

    @app.callback(Output("analysis-model", "options"), Output("analysis-model", "value"),
                  Output("analysis-model-wrap", "style"), Output("cluster-method-wrap", "style"),
                  Output("cluster-x-wrap", "style"), Output("cluster-y-wrap", "style"),
                  Input("analysis-kind", "value"), State("analysis-model", "value"))
    def update_model_options(analysis, current):
        if analysis == "Regression":
            values = ["lasso", "ridge", "elastic_net"]
        elif analysis in {"ROC curves", "Confusion matrix", "Classification"}:
            values = ["knn", "decision_tree", "naive_bayes", "lda"]
        else:
            values = ["all"]
        options = [{"label": item.replace("_", " ").title(), "value": item} for item in values]
        model_style = {} if analysis in {"Regression", "ROC curves", "Confusion matrix", "Classification"} else {"display": "none"}
        cluster_style = {} if analysis == "Cluster scatter" else {"display": "none"}
        return options, current if current in values else values[0], model_style, cluster_style, cluster_style, cluster_style

    @app.callback(Output("analysis-graph", "figure"), Output("analysis-observation", "children"),
                  Output("analysis-table", "children"), Input("analysis-kind", "value"),
                  Input("analysis-model", "value"), Input("cluster-x", "value"), Input("cluster-y", "value"),
                  Input("cluster-method", "value"), *filters)
    def update_analysis(analysis, model, x, y, method, carrier, origin, destination, delay_range):
        # Report-based results follow the selected Phase 2 model; cluster points also follow the global flight slice.
        fig, observation = analytics_figure(analysis, model or "knn", x or "distance", y or "arr_delay", method or "kmeans",
                                            filtered_flights(carrier, origin, destination, delay_range))
        return fig, observation, text_table(report_frame(analysis))

    @app.callback(Output("filtered-download", "data"), Input("download-btn", "n_clicks"),
                  *[State(item.component_id, item.component_property) for item in filters],
                  prevent_initial_call=True)
    def download_flights(clicks, carrier, origin, destination, delay_range):
        view = filtered_flights(carrier, origin, destination, delay_range)
        return dcc.send_data_frame(view.to_csv, "filtered_flights.csv", index=False)

    @app.callback(Output("report-download", "data"), Input("report-download-btn", "n_clicks"),
                  State("analysis-kind", "value"), prevent_initial_call=True)
    def download_report(clicks, analysis):
        frame = report_frame(analysis)
        if frame.empty:
            return None
        return dcc.send_data_frame(frame.to_csv, f"{analysis.lower().replace(' ', '_')}_report.csv", index=False)
