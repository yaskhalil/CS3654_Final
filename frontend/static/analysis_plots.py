# python3 -m frontend.static.analysis_plots
"""phase 2 pictures from reports/"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

R = "reports/"
FIG_DIR = "frontend/static/figures"

sns.set_theme(style="whitegrid", font_scale=1.3)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close(fig)


def read(name):
    return pd.read_csv(R + name, index_col=0)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    # acf
    acf = read("acf.csv")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.stem(acf.index, acf["acf"], label="ACF")
    ax.axhline(acf["band"].iloc[0], color="red", ls="--", label="95% band")
    ax.axhline(-acf["band"].iloc[0], color="red", ls="--")
    ax.set(title="ACF of daily mean delay", xlabel="lag (days)", ylabel="autocorrelation")
    ax.legend()
    save(fig, "acf_correlogram.png")

    # covariance + corr
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, name in zip(axes, ["covariance", "pearson_corr"]):
        sns.heatmap(read(f"{name}.csv"), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set(title=name, xlabel="feature", ylabel="feature")
    save(fig, "cov_corr_heatmap.png")

    # regression coefs (top 10)
    coefs = read("regression_coefs.csv")
    coefs = coefs.loc[coefs["lasso"].abs().sort_values().index[-10:]]
    fig, ax = plt.subplots(figsize=(10, 6))
    coefs.plot.barh(ax=ax)
    ax.set(title="Top 10 coefficients", xlabel="coefficient", ylabel="feature")
    save(fig, "regression_coefs.png")

    # regression fit
    fit = pd.read_csv(R + "regression_pred.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(fit["actual"], fit["predicted"], s=6, label="flights")
    ax.plot([-50, 300], [-50, 300], color="red", label="perfect fit")
    ax.set(title="Predicted vs actual delay", xlabel="actual (min)", ylabel="predicted (min)")
    ax.legend()
    save(fig, "regression_fit.png")

    # vif
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(read("vif.csv").index, read("vif.csv")["vif"], label="VIF")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(title="VIF (under 5 is fine)", xlabel="VIF", ylabel="feature")
    ax.legend()
    save(fig, "vif.png")

    # pca scree
    pca = read("pca_report.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pca[["variance", "cumulative"]].plot(ax=ax, marker="o")
    ax.set(title="PCA explained variance", xlabel="component", ylabel="share of variance")
    save(fig, "pca_scree.png")

    # outliers before/after
    out = read("outliers.csv")["value"]
    stat = pd.DataFrame({"before": [out["mean_before"], out["std_before"]],
                         "after": [out["mean_after"], out["std_after"]]}, index=["mean", "std"])
    fig, ax = plt.subplots(figsize=(7, 5))
    stat.plot.bar(ax=ax, rot=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f")
    ax.set(title="arr_delay before vs after IQR", xlabel="statistic", ylabel="minutes")
    save(fig, "outliers_before_after.png")

    # silhouette
    fig, ax = plt.subplots(figsize=(8, 4.5))
    read("cluster_scores.csv").plot(ax=ax, marker="o")
    ax.set(title="Silhouette score by k", xlabel="k", ylabel="silhouette")
    save(fig, "cluster_silhouette.png")

    # classifier compare
    fig, ax = plt.subplots(figsize=(11, 4.5))
    read("classifier_compare.csv").plot.bar(ax=ax, rot=0)
    ax.set(title="Classifier scores (test set)", xlabel="model", ylabel="score")
    save(fig, "classifier_compare.png")

    # roc
    auc = read("eval_scores.csv")["test_auc"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for model, g in pd.read_csv(R + "roc_curves.csv").groupby("model", sort=False):
        ax.plot(g["fpr"], g["tpr"], label=f"{model} ({auc[model]:.2f})")
    ax.plot([0, 1], [0, 1], "k--", label="random")
    ax.set(title="ROC curves (AUC)", xlabel="false positive rate", ylabel="true positive rate")
    ax.legend()
    save(fig, "roc_curves.png")

    # confusion matrices
    ev = read("eval_scores.csv")
    fig, axes = plt.subplots(1, len(ev), figsize=(18, 4))
    for ax, (model, r) in zip(axes, ev.iterrows()):
        sns.heatmap([[r.tn, r.fp], [r.fn, r.tp]], annot=True, fmt=".0f", cbar=False, ax=ax,
                    xticklabels=["on time", "late"], yticklabels=["on time", "late"])
        ax.set(title=model, xlabel="predicted", ylabel="actual")
    save(fig, "confusion_matrices.png")

    print(f"saved to {FIG_DIR}")
