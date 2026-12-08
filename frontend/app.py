# python3 -m frontend.app
"""flights dashboard"""
import base64
import os
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, dcc, html
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

R = "reports/"
FIG_DIR = "frontend/static/figures/"
NUM = ["dep_delay", "arr_delay", "air_time", "distance"]
CAT = ["carrier", "origin", "dest", "name"]
MODELS = ["knn", "decision_tree", "naive_bayes", "lda", "logistic_regression"]

# load
df = pd.read_csv("data/silver/flights_clean.csv")
df["month"] = pd.to_datetime(df["time_hour"]).dt.month


def read(name, **kw):
    # read report
    return pd.read_csv(R + name, **kw)


def table(d):
    # df to bootstrap table
    return dbc.Table.from_dataframe(d.round(2), striped=True, bordered=True, size="sm")


def card(title, *body):
    # card with header
    return dbc.Card([dbc.CardHeader(title), dbc.CardBody(list(body))], className="mb-3")


def graph(id):
    # graph + spinner
    return dbc.Spinner(dcc.Graph(id=id))


def radio(id, options):
    # radio buttons
    return dbc.RadioItems(id=id, options=options, value=options[0], inline=True)


def select(id, options):
    # dropdown
    return dbc.Select(id=id, options=options, value=options[0])


def img(name):
    # png to html img
    data = base64.b64encode(open(FIG_DIR + name, "rb").read()).decode()
    return html.Img(src="data:image/png;base64," + data, style={"width": "100%"})


def sliced(months):
    # months from slider
    return df[df["month"].between(*months)]


# top bar
navbar = dbc.Navbar(dbc.Container([
    dbc.NavbarBrand("NYC Flights 2013"),
    dbc.DropdownMenu(label="Links", children=[
        dbc.DropdownMenuItem("Dataset", href="https://www.kaggle.com/datasets/mahoora00135/flights"),
        dbc.DropdownMenuItem("scikit-learn", href="https://scikit-learn.org"),
    ])]), color="dark", dark=True)

# month slider
month_slider = card("Slice the data by month",
                    dcc.RangeSlider(id="months", min=1, max=12, step=1, value=[1, 12],
                                    marks={m: str(m) for m in range(1, 13)}),
                    html.H6(["Flights: ", dbc.Badge(id="n_badge"), "  Mean arrival delay: ", dbc.Badge(id="mean_badge")]))

# tabs
tab_features = dbc.Tab(label="Features", children=[dbc.Row([
    dbc.Col(card("Numerical feature",
                 select("num", NUM), radio("num_plot", ["histogram", "box", "violin"]), graph("num_fig"))),
    dbc.Col(card("Categorical feature (sorted, with counts)",
                 select("cat", CAT), graph("cat_fig"),
                 dbc.Button("Download sliced data", id="dl_btn"), dcc.Download(id="dl"),
                 dbc.Tooltip("CSV of the months picked above", target="dl_btn"))),
])])

tab_clean = dbc.Tab(label="Cleaning + split", children=[card(
    "Cleaning and train/test split",
    radio("clean_pick", ["rows dropped", "head", "describe", "split check"]), html.Div(id="clean_table"))])

tab_similar = dbc.Tab(label="Similarity + ACF", children=[dbc.Row([
    dbc.Col(card("Covariance / correlation / distance",
                 radio("sim_pick", ["covariance", "pearson", "euclidean", "manhattan", "cosine"]), graph("sim_fig"))),
    dbc.Col(card("ACF of daily mean delay",
                 html.H6("max lag"), dcc.Slider(id="lag", min=5, max=30, step=5, value=30), graph("acf_fig"))),
])])

tab_tests = dbc.Tab(label="Tests + regression", children=[dbc.Row([
    dbc.Col(card("t-test and F-test (on sliced data, alpha = 0.05)",
                 select("pair", ["EWR vs JFK", "EWR vs LGA", "JFK vs LGA"]), html.Div(id="test_out"))),
    dbc.Col(card("Regression: lasso, ridge, elastic net",
                 select("reg", ["lasso", "ridge", "elastic_net"]), html.H6(id="reg_badges"), graph("reg_fig"),
                 html.H6("VIF"), table(read("vif.csv").rename(columns={"Unnamed: 0": "feature"})))),
])])

tab_pca = dbc.Tab(label="PCA + outliers", children=[dbc.Row([
    dbc.Col(card("PCA / SVD", html.H6("components kept"),
                 dcc.Slider(id="pcs", min=1, max=6, step=1, value=4), html.H6(id="pca_badge"), graph("pca_fig"))),
    dbc.Col(card("Outliers (IQR rule on arr_delay)", html.H6("IQR multiplier"),
                 dcc.Slider(id="iqr", min=1, max=3, step=0.5, value=1.5), html.H6(id="out_badge"), graph("out_fig"))),
])])

tab_class = dbc.Tab(label="Classification", children=[dbc.Row([
    dbc.Col(card("ROC curves", dbc.Checklist(id="roc_models", options=MODELS, value=MODELS, inline=True), graph("roc_fig"))),
    dbc.Col(card("Confusion matrix + scores", select("cm_model", MODELS), html.H6(id="cm_badges"), graph("cm_fig"))),
])])

tab_cluster = dbc.Tab(label="Clustering", children=[card(
    "k-means vs GMM (3,000 sliced flights)",
    radio("algo", ["k-means", "GMM"]), html.H6("k"), dcc.Slider(id="k", min=2, max=6, step=1, value=2),
    html.H6(id="sil_badge"), graph("cl_fig"))])

tab_static = dbc.Tab(label="Static figures", children=[card(
    "Static figures", select("png", sorted(os.listdir(FIG_DIR))), html.Div(id="png_out"))])

# app
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server
app.layout = dbc.Container([
    navbar,
    html.H1("Flight delays dashboard", className="my-3"),
    month_slider,
    dbc.Tabs([tab_features, tab_clean, tab_similar, tab_tests, tab_pca, tab_class, tab_cluster, tab_static]),
])


# callbacks
@app.callback(Output("n_badge", "children"), Output("mean_badge", "children"), Input("months", "value"))
def badges(months):
    # top badges
    d = sliced(months)
    return f"{len(d):,}", f"{d['arr_delay'].mean():.2f} min"


@app.callback(Output("num_fig", "figure"), Input("num", "value"), Input("num_plot", "value"), Input("months", "value"))
def num_fig(col, kind, months):
    # numeric plot
    d = sliced(months).sample(5000, random_state=42)
    if kind == "histogram":
        return px.histogram(d, x=col, color="origin", title=f"{col} histogram")
    return getattr(px, kind)(d, x="origin", y=col, color="origin", title=f"{col} {kind} plot")


@app.callback(Output("cat_fig", "figure"), Input("cat", "value"), Input("months", "value"))
def cat_fig(col, months):
    # categorical bar
    counts = sliced(months)[col].value_counts().head(15)
    return px.bar(x=counts.index, y=counts.values, text=counts.values, labels={"x": col, "y": "flights"},
                  title=f"Flights by {col}")


@app.callback(Output("dl", "data"), Input("dl_btn", "n_clicks"), State("months", "value"), prevent_initial_call=True)
def download(n, months):
    # download csv
    return dcc.send_data_frame(sliced(months).to_csv, "flights_sliced.csv", index=False)


@app.callback(Output("clean_table", "children"), Input("clean_pick", "value"))
def clean_table(pick):
    # cleaning tables
    files = {"rows dropped": "silver_drops.csv", "head": "silver_head.csv",
             "describe": "silver_describe.csv", "split check": "split_check.csv"}
    return table(read(files[pick]).rename(columns={"Unnamed: 0": ""}))


@app.callback(Output("sim_fig", "figure"), Input("sim_pick", "value"))
def sim_fig(pick):
    # similarity heatmap
    if pick in ["covariance", "pearson"]:
        m = read("covariance.csv" if pick == "covariance" else "pearson_corr.csv", index_col=0)
    else:
        m = read("origin_distances.csv", index_col=0).loc[pick].set_index("origin")
    return px.imshow(m, text_auto=".2f", color_continuous_scale="RdBu_r", title=pick)


@app.callback(Output("acf_fig", "figure"), Input("lag", "value"))
def acf_fig(lag):
    # acf
    a = read("acf.csv").head(lag + 1)
    fig = px.bar(a, x="lag", y="acf", title="ACF (dashed = 95% band)")
    fig.add_hline(y=a["band"][0], line_dash="dash")
    fig.add_hline(y=-a["band"][0], line_dash="dash")
    return fig


@app.callback(Output("test_out", "children"), Input("pair", "value"), Input("months", "value"))
def tests(pair, months):
    # t-test + f-test
    d = sliced(months)
    a, b = pair.split(" vs ")
    t, p_t = stats.ttest_ind(d[d["origin"] == a]["arr_delay"], d[d["origin"] == b]["arr_delay"], equal_var=False)
    f, p_f = stats.f_oneway(*[g["arr_delay"] for _, g in d.groupby("carrier") if len(g) > 1])
    rows = pd.DataFrame({"test": ["t-test", "F-test"],
                         "H0": [f"{a} mean = {b} mean", "all carriers same mean"],
                         "statistic": [t, f], "p_value": [f"{p_t:.2e}", f"{p_f:.2e}"],
                         "conclusion": ["reject H0" if p < 0.05 else "keep H0" for p in (p_t, p_f)]})
    return table(rows)


@app.callback(Output("reg_fig", "figure"), Output("reg_badges", "children"), Input("reg", "value"))
def reg(model):
    # regression
    coefs = read("regression_coefs.csv", index_col=0)[model]
    top = coefs[coefs.abs().sort_values().index[-10:]]
    s = read("regression_scores.csv", index_col=0).loc[model]
    fig = px.bar(x=top.values, y=top.index, labels={"x": "coefficient", "y": "feature"}, title=f"{model} top 10 coefficients")
    return fig, ["R²: ", dbc.Badge(f"{s.r2:.2f}"), "  MAE: ", dbc.Badge(f"{s.mae:.2f}"), "  alpha: ", dbc.Badge(f"{s.alpha:.2f}")]


@app.callback(Output("pca_fig", "figure"), Output("pca_badge", "children"), Input("pcs", "value"))
def pca(n):
    # pca
    p = read("pca_report.csv", index_col=0)
    p["kept"] = ["yes" if i < n else "no" for i in range(len(p))]
    fig = px.bar(p, x=p.index, y="variance", color="kept", text_auto=".2f", title="Explained variance per PC")
    return fig, ["variance kept: ", dbc.Badge(f"{p['cumulative'].iloc[n - 1]:.2f}"),
                 "  condition number: ", dbc.Badge(f"{p['condition_number'].iloc[0]:.2f}")]


@app.callback(Output("out_fig", "figure"), Output("out_badge", "children"), Input("iqr", "value"), Input("months", "value"))
def outliers(m, months):
    # outliers
    x = sliced(months)["arr_delay"]
    q1, q3 = x.quantile([0.25, 0.75])
    keep = x.between(q1 - m * (q3 - q1), q3 + m * (q3 - q1))
    d = pd.DataFrame({"arr_delay": x, "outlier": ~keep}).sample(5000, random_state=42)
    fig = px.box(d, y="arr_delay", color="outlier", title="Kept vs outlier flights")
    return fig, ["removed: ", dbc.Badge(f"{(~keep).mean() * 100:.2f}%"),
                 "  mean before: ", dbc.Badge(f"{x.mean():.2f}"), "  after: ", dbc.Badge(f"{x[keep].mean():.2f}")]


@app.callback(Output("roc_fig", "figure"), Input("roc_models", "value"))
def roc(models):
    # roc
    r = read("roc_curves.csv")
    fig = px.line(r[r["model"].isin(models)], x="fpr", y="tpr", color="model", title="ROC curves (test set)")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
    return fig


@app.callback(Output("cm_fig", "figure"), Output("cm_badges", "children"), Input("cm_model", "value"))
def cm(model):
    # confusion matrix
    e = read("eval_scores.csv", index_col=0).loc[model]
    c = read("classifier_compare.csv", index_col=0).loc[model]
    fig = px.imshow([[e.tn, e.fp], [e.fn, e.tp]], text_auto=True, x=["on time", "late"], y=["on time", "late"],
                    labels={"x": "predicted", "y": "actual"}, title=f"{model} confusion matrix")
    return fig, ["AUC: ", dbc.Badge(f"{e.test_auc:.2f}"), "  CV AUC: ", dbc.Badge(f"{e.cv_auc_mean:.2f}"),
                 "  F1: ", dbc.Badge(f"{c.f1:.2f}"), "  accuracy: ", dbc.Badge(f"{c.accuracy:.2f}")]


@app.callback(Output("cl_fig", "figure"), Output("sil_badge", "children"),
              Input("algo", "value"), Input("k", "value"), Input("months", "value"))
def cluster(algo, k, months):
    # clustering
    d = sliced(months).sample(3000, random_state=42)
    X = StandardScaler().fit_transform(d[NUM])
    model = KMeans(k, random_state=42) if algo == "k-means" else GaussianMixture(k, random_state=42)
    d["cluster"] = model.fit_predict(X).astype(str)
    fig = px.scatter(d, x="dep_delay", y="arr_delay", color="cluster", title=f"{algo}, k = {k}")
    return fig, ["silhouette: ", dbc.Badge(f"{silhouette_score(X, d['cluster']):.2f}")]


@app.callback(Output("png_out", "children"), Input("png", "value"))
def png(name):
    # static picture
    return img(name)


if __name__ == "__main__":
    # run
    app.run(debug=False)
