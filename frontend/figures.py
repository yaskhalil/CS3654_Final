"""Figure builders used by the interactive exploration and analytics tabs."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from frontend.data import DATA, report

px.defaults.template = "plotly_white"
COLORS = px.colors.qualitative.Set2


def styled(fig, height=390):
    fig.update_layout(height=height, margin=dict(l=35, r=20, t=50, b=35),
                      legend_title_text="", font=dict(family="Inter, Arial, sans-serif"))
    fig.update_xaxes(hoverformat=".2f")
    fig.update_yaxes(hoverformat=".2f")
    return fig


def blank(message):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=15))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return styled(fig)


def grouped_exploration(df, x, y, category, kind, sample_size=4000):
    if df.empty:
        return blank("No flights match these filters."), "The selected filters returned no flights."
    d = df.sample(min(sample_size, len(df)), random_state=23).copy()
    if kind in {"bar_group", "bar_stack", "count", "pie", "area"}:
        if x not in d:
            x = "carrier"
        if kind == "count":
            counts = d[x].value_counts().head(25).sort_values(ascending=False).rename_axis(x).reset_index(name="Flights")
            fig = px.bar(counts, x=x, y="Flights", color=x, title=f"Flight count by {x}")
            fig.update_traces(text=counts["Flights"].map(lambda value: f"{value:,}"), textposition="outside")
            observation = f"{counts.iloc[0][x]} has the highest count in this filtered sample ({counts.iloc[0]['Flights']:,} flights)."
        elif kind == "pie":
            counts = d[x].value_counts().head(10).rename_axis(x).reset_index(name="Flights")
            fig = px.pie(counts, names=x, values="Flights", hole=.35, title=f"Share of flights by {x}")
            fig.update_traces(textinfo="label+value+percent")
            observation = f"The largest category is {counts.iloc[0][x]} ({counts.iloc[0]['Flights'] / counts['Flights'].sum():.1%} of the displayed sample)."
        elif kind in {"bar_group", "bar_stack"}:
            if category not in d or category == x:
                category = "origin" if x != "origin" else "carrier"
            for col in [x, category]:
                if d[col].nunique() > 30:
                    keep = d[col].value_counts().head(30).index
                    d = d[d[col].isin(keep)]
            grouped = d.groupby([x, category], observed=True)[y].mean().reset_index()
            grouped = grouped.sort_values(y)
            fig = px.bar(grouped, x=x, y=y, color=category, barmode="group" if kind == "bar_group" else "stack",
                         title=f"Mean {y} by {x}, split by {category}")
            fig.update_traces(texttemplate="%{y:.2f}", textposition="auto")
            observation = f"Bars compare mean {y} across {x}, with {category} shown by color."
        else:
            if d[category].nunique() > 25:
                keep = d[category].value_counts().head(25).index
                d = d[d[category].isin(keep)]
            agg = d.groupby(["date", category], observed=True)[y].mean().reset_index()
            fig = px.area(agg, x="date", y=y, color=category, title=f"Daily mean {y} by {category}")
            fig.update_xaxes(nticks=8)
            observation = f"The area chart compares daily mean {y} across {category} groups."
        return styled(fig), observation

    if kind in {"hist_kde", "density"}:
        if not pd.api.types.is_numeric_dtype(d[x]):
            x = "arr_delay"
        vals = d[x].dropna().to_numpy()
        fig = go.Figure()
        fig.add_histogram(x=vals, histnorm="probability density" if kind == "density" else "", nbinsx=55,
                          name="Flights", opacity=.65)
        if len(vals) > 2:
            grid = np.linspace(np.quantile(vals, .01), np.quantile(vals, .99), 250)
            try:
                kde = stats.gaussian_kde(vals)
                density = kde(grid)
                if kind == "hist_kde":
                    density *= len(vals) * (grid[1] - grid[0]) * 55 / max(1, np.ptp(vals))
                fig.add_scatter(x=grid, y=density, mode="lines", name="KDE", line=dict(width=3, color="#ef8354"))
            except (ValueError, np.linalg.LinAlgError):
                pass
        fig.update_layout(title=f"{'Density' if kind == 'density' else 'Histogram and KDE'} of {x}", xaxis_title=x)
        observation = f"The median {x} is {d[x].median():.2f}; the mean is {d[x].mean():.2f}."
    elif kind == "pair":
        cols = [c for c in [x, y, "distance", "air_time"] if c in d and pd.api.types.is_numeric_dtype(d[c])]
        cols = list(dict.fromkeys(cols))[:4]
        fig = px.scatter_matrix(d[cols], dimensions=cols, color=category if category in d else None,
                                title="Pair plot of selected numeric features", opacity=.45)
        observation = "The diagonal shows each feature distribution; off-diagonal panels show pairwise relationships."
    elif kind == "corr":
        cols = [x, y] + [c for c in ["dep_delay", "arr_delay", "air_time", "distance"] if c in d]
        cols = list(dict.fromkeys(c for c in cols if c in d and pd.api.types.is_numeric_dtype(d[c])))
        corr = d[cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                        title="Correlation heatmap")
        strongest = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack().sort_values(ascending=False)
        observation = f"The strongest displayed relationship is {strongest.index[0][0]} with {strongest.index[0][1]} (|r| = {strongest.iloc[0]:.2f})." if len(strongest) else "Select two numeric features to compare their correlation."
    elif kind == "qq":
        if not pd.api.types.is_numeric_dtype(d[x]):
            x = "arr_delay"
        vals = d[x].dropna().to_numpy()
        theoretical, ordered = stats.probplot(vals, dist="norm", fit=False)
        slope, intercept, r = stats.probplot(vals, dist="norm")[1]
        fig = go.Figure(go.Scatter(x=theoretical, y=ordered, mode="markers", name="Observed", marker=dict(size=4, opacity=.4)))
        fig.add_scatter(x=theoretical, y=slope * np.asarray(theoretical) + intercept, mode="lines", name="Normal reference")
        fig.update_layout(title=f"Normal Q–Q plot of {x}", xaxis_title="Theoretical quantiles", yaxis_title="Observed quantiles")
        observation = f"The Q–Q correlation is {r:.2f}; departures from the line indicate non-normal tails or skew."
    elif kind in {"box", "violin"}:
        if d[category].nunique() > 25:
            keep = d[category].value_counts().head(25).index
            d = d[d[category].isin(keep)]
        fig = px.box(d, x=category, y=y, color=category, points=False, title=f"{y} spread by {category}") if kind == "box" else px.violin(d, x=category, y=y, color=category, box=True, points=False, title=f"{y} density by {category}")
        groups = d.groupby(category, observed=True)[y].median().sort_values()
        observation = f"{groups.index[0]} has the lowest median {y} ({groups.iloc[0]:.2f}); {groups.index[-1]} has the highest ({groups.iloc[-1]:.2f})."
    elif kind == "joint":
        if not pd.api.types.is_numeric_dtype(d[x]):
            x = "dep_delay"
        fig = px.density_contour(d, x=x, y=y, color=category if category in d else None, title=f"Joint density and scatter: {x} vs {y}")
        fig.add_trace(go.Scattergl(x=d[x], y=d[y], mode="markers", name="Flights", marker=dict(size=3, opacity=.22, color="#263f73")))
        corr = d[[x, y]].corr().iloc[0, 1]
        observation = f"{x} and {y} have a sample correlation of {corr:.2f}; contours show where flights concentrate."
    elif kind == "3d":
        if not pd.api.types.is_numeric_dtype(d[x]):
            x = "dep_delay"
        z = "distance" if x != "distance" and y != "distance" else "air_time"
        fig = px.scatter_3d(d, x=x, y=y, z=z, color=category if category in d else None, opacity=.55,
                            title=f"3D relationship: {x}, {y}, {z}")
        observation = f"Rotate the point cloud to compare {x}, {y}, and {z} across {category}."
    elif kind == "contour":
        if not pd.api.types.is_numeric_dtype(d[x]):
            x = "dep_delay"
        fig = px.density_contour(d, x=x, y=y, color=category if category in d else None,
                                 title=f"Contour density: {x} vs {y}", marginal_x="histogram", marginal_y="histogram")
        observation = f"The contour levels reveal the concentration of flights across {x} and {y}."
    else:
        # Line chart with daily mean and an ordinary least-squares fit.
        if x in {"date", "time_hour"}:
            line = d.groupby("date", as_index=False)[y].mean()
            fig = px.line(line, x="date", y=y, title=f"Daily mean {y}")
            fig.update_xaxes(nticks=8)
            observation = f"Daily mean {y} ranges from {line[y].min():.2f} to {line[y].max():.2f} in the filtered view."
        elif not pd.api.types.is_numeric_dtype(d[x]):
            line = d.groupby(x, observed=True, as_index=False)[y].mean().sort_values(y)
            fig = px.bar(line, x=x, y=y, color=x, title=f"Mean {y} by {x}")
            fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
            observation = f"{line.iloc[-1][x]} has the highest mean {y} ({line.iloc[-1][y]:.2f}) in the filtered sample."
        else:
            vals = d[[x, y]].dropna()
            fig = px.scatter(vals, x=x, y=y, opacity=.4, title=f"Regression fit: {y} by {x}")
            if len(vals) > 2 and vals[x].nunique() > 1:
                slope, intercept = np.polyfit(vals[x], vals[y], 1)
                grid = np.linspace(vals[x].min(), vals[x].max(), 100)
                fig.add_scatter(x=grid, y=slope * grid + intercept, mode="lines", name="Linear fit", line=dict(color="#e76f51", width=3))
            observation = f"The sample correlation between {x} and {y} is {vals.corr().iloc[0, 1]:.2f}."
    return styled(fig, 450), observation


def story_figure(df):
    if df.empty:
        return blank("No flights match these filters.")
    d = df.sample(min(6000, len(df)), random_state=23)
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Daily mean arrival delay", "Flights by carrier",
                                                      "Arrival delay by origin", "Departure vs arrival delay"))
    daily = d.groupby("date")["arr_delay"].mean().sort_index()
    fig.add_trace(go.Scatter(x=daily.index, y=daily.values, mode="lines", name="Daily delay", line=dict(color=COLORS[0])), 1, 1)
    carriers = d.carrier.value_counts().head(8).sort_values()
    fig.add_trace(go.Bar(x=carriers.values, y=carriers.index, orientation="h", name="Flights", marker_color=COLORS[1],
                         text=carriers.values, textposition="outside"), 1, 2)
    for name, group in d.groupby("origin"):
        fig.add_trace(go.Box(y=group.arr_delay, name=name, boxpoints=False), 2, 1)
    fig.add_trace(go.Scattergl(x=d.dep_delay, y=d.arr_delay, mode="markers", name="Flight", marker=dict(size=4, opacity=.3, color=COLORS[2])), 2, 2)
    return styled(fig, 620)


def analytics_figure(analysis, model="knn", x="distance", y="arr_delay", method="kmeans", filtered=None):
    if analysis == "Autocorrelation":
        d = report("acf")
        fig = go.Figure(go.Bar(x=d.lag, y=d.acf, name="ACF", marker_color=COLORS[0]))
        fig.add_hline(y=d.band.iloc[0], line_dash="dash", line_color="#e76f51")
        fig.add_hline(y=-d.band.iloc[0], line_dash="dash", line_color="#e76f51")
        fig.update_layout(title="Daily arrival delay correlogram", xaxis_title="Lag (days)", yaxis_title="Autocorrelation")
        return styled(fig), "Lag 1 has the strongest nonzero autocorrelation; the dashed lines show the 95% reference band."
    if analysis == "Regression":
        scores, coefs = report("regression_scores"), report("regression_coefs", index_col=0)
        if model not in scores.model.values:
            model = scores.model.iloc[0]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Reported test scores", f"{model} standardized coefficients"))
        fig.add_trace(go.Bar(x=scores.model, y=scores.r2, name="R²", marker_color=COLORS[0]), 1, 1)
        fig.add_trace(go.Bar(x=scores.model, y=scores.mae, name="MAE (minutes)", marker_color=COLORS[1]), 1, 1)
        if model in coefs:
            top = coefs[model].sort_values(key=abs).tail(12)
            fig.add_trace(go.Bar(x=top.values, y=top.index, orientation="h", name="Coefficient", marker_color=np.where(top.values >= 0, COLORS[0], COLORS[2])), 1, 2)
        fig.update_layout(barmode="group", title="Regularized regression results")
        return styled(fig, 460), f"{model} test R² is {scores.loc[scores.model == model, 'r2'].iloc[0]:.2f}; the coefficient panel shows the strongest standardized terms."
    if analysis == "ROC curves":
        d = report("roc")
        if model not in d.model.values:
            model = d.model.iloc[0]
        d = d[d.model == model]
        fig = px.line(d, x="fpr", y="tpr", title=f"ROC curve · {model}", labels={"fpr": "False positive rate", "tpr": "True positive rate"})
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#888"))
        auc = report("evaluation").set_index("model").test_auc.get(model, np.nan)
        fig.update_layout(title=f"ROC curve · {model} · test AUC {auc:.2f}")
        return styled(fig), f"The selected model's test AUC is {auc:.2f}; curves nearer the upper-left corner separate classes better."
    if analysis == "Confusion matrix":
        d = report("evaluation").set_index("model")
        if model not in d.index:
            model = d.index[0]
        row = d.loc[model]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        fig = px.imshow(matrix, text_auto=True, x=["Predicted on time", "Predicted delayed"],
                        y=["Actual on time", "Actual delayed"], color_continuous_scale="Blues", title=f"Confusion matrix · {model}")
        return styled(fig), f"{model} correctly flags {int(row.tp):,} delayed flights and misses {int(row.fn):,}."
    if analysis == "PCA variance":
        d = report("pca")
        fig = go.Figure()
        fig.add_bar(x=d.iloc[:, 0], y=d.variance, name="Explained variance")
        fig.add_scatter(x=d.iloc[:, 0], y=d.cumulative, name="Cumulative", mode="lines+markers", yaxis="y2")
        fig.update_layout(title="PCA scree and cumulative variance", xaxis_title="Principal component",
                          yaxis=dict(title="Explained variance"), yaxis2=dict(title="Cumulative variance", overlaying="y", side="right", range=[0, 1]))
        return styled(fig), f"The first four components explain {d.cumulative.iloc[min(3, len(d)-1)]:.0%} of variance."
    if analysis == "Cluster scatter":
        source = filtered if filtered is not None else DATA
        if source.empty:
            return blank("No flights match these filters."), "Adjust the global flight filters to view a cluster sample."
        d = source.sample(min(4500, len(source)), random_state=42).copy()
        if len(d) < 4:
            return blank("At least four flights are needed for four clusters."), "Widen the filters to include more flights."
        xx, yy = d[x if x in d else "distance"], d[y if y in d else "arr_delay"]
        if xx.name == yy.name:
            yy = d["arr_delay" if xx.name != "arr_delay" else "dep_delay"]
        from sklearn.mixture import GaussianMixture
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        coordinates = StandardScaler().fit_transform(d[[xx.name, yy.name]].fillna(0))
        if method == "gmm":
            labels = GaussianMixture(n_components=4, random_state=42).fit_predict(coordinates)
        else:
            labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(coordinates)
        d["Cluster"] = labels.astype(str)
        fig = px.scatter(d, x=xx.name, y=yy.name, color="Cluster", opacity=.55,
                         title=f"Interactive cluster view · {method} groups by {xx.name}", render_mode="webgl")
        return styled(fig, 450), f"The chart samples {len(d):,} flights and colors them into four {method} comparison groups. Choose numeric axes to inspect different structure."
    if analysis == "Classification":
        d = report("classifiers")
        if model not in d.model.values:
            model = d.model.iloc[0]
        d["selection"] = np.where(d.model == model, "Selected model", "Other models")
        fig = px.bar(d, x="model", y=["accuracy", "precision", "recall", "f1"], color="selection", barmode="group", title=f"Classifier comparison · selected {model}")
        return styled(fig), f"{model} is highlighted. F1 balances precision and recall; compare it with accuracy when classes are imbalanced."
    if analysis == "Similarity":
        d = report("correlation", index_col=0)
        fig = px.imshow(d, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", title="Pearson correlation")
        return styled(fig), f"Arrival and departure delay have a strong positive correlation ({d.loc['dep_delay', 'arr_delay']:.2f})."
    if analysis == "Covariance":
        d = report("covariance", index_col=0)
        fig = px.imshow(d, text_auto=".2f", color_continuous_scale="RdBu_r", title="Feature covariance matrix")
        return styled(fig), f"Departure and arrival delay covariance is {d.loc['dep_delay', 'arr_delay']:.2f} minutes²."
    if analysis == "Origin distance":
        d = report("distances", index_col=0)
        if "origin" in d:
            d = d.set_index("origin")
        d = d.apply(pd.to_numeric, errors="coerce")
        fig = px.imshow(d, text_auto=".2f", color_continuous_scale="Blues", title="Origin similarity distances")
        return styled(fig), "Smaller distance values indicate more similar origin profiles."
    if analysis == "VIF":
        d = report("vif", index_col=0).reset_index()
        d.columns = ["Feature", "VIF"]
        fig = px.bar(d.sort_values("VIF"), x="VIF", y="Feature", orientation="h", title="Variance inflation factors")
        return styled(fig), f"The largest reported VIF is {d.VIF.max():.2f}; values near 1 indicate little linear redundancy."
    if analysis == "Outlier analysis":
        d = report("outliers", index_col=0).reset_index()
        d.columns = ["Measure", "Value"]
        fig = px.bar(d, x="Measure", y="Value", title="IQR outlier summary")
        return styled(fig), f"The IQR rule flags {int(d.loc[d.Measure == 'outliers', 'Value'].iloc[0]):,} arrival-delay outliers."
    if analysis == "Statistical tests":
        d = report("tests")
        fig = go.Figure(go.Bar(x=d.test, y=d.statistic, marker_color=COLORS[0], text=d.conclusion))
        fig.update_layout(title="Test statistics", yaxis_title="Statistic")
        return styled(fig), "The report rejects both equal-mean null hypotheses at the reported significance level."
    if analysis == "Data split":
        d = report("split")
        fig = px.bar(d, x="stage" if "stage" in d else d.columns[0], y=d.columns[-1], title="Delay-rate consistency across data splits")
        return styled(fig), "Similar delay rates across full, train and test sets suggest the split preserves the class balance."
    return blank("Choose an analysis."), "Select an analysis to see its result and observation."
