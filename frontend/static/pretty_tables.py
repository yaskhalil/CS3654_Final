# python3 -m frontend.static.pretty_tables
"""summary tables for the report"""
import os
import pandas as pd
from prettytable import PrettyTable

R = "reports/"
OUT_PATH = "reports/pretty_tables.txt"

TABLES = {
    "Rows dropped in cleaning": "silver_drops.csv",
    "Cleaned data: describe()": "silver_describe.csv",
    "Delay rate before and after the split": "split_check.csv",
    "Normality: raw vs log": "normality_results.csv",
    "Covariance": "covariance.csv",
    "Pearson correlation": "pearson_corr.csv",
    "Distances between airports": "origin_distances.csv",
    "Hypothesis tests": "stat_tests.csv",
    "Regression scores": "regression_scores.csv",
    "VIF": "vif.csv",
    "PCA / SVD": "pca_report.csv",
    "Outliers (IQR)": "outliers.csv",
    "Clustering: silhouette by k": "cluster_scores.csv",
    "Classifier comparison": "classifier_compare.csv",
    "Cross-validation + AUC + confusion matrix": "eval_scores.csv",
}


def to_pretty(df, title):
    # df to table
    t = PrettyTable()
    t.title = title
    t.field_names = [str(c) for c in df.columns]
    for row in df.itertuples(index=False):
        t.add_row([f"{v:.2f}" if isinstance(v, float) else v for v in row])
    t.align = "r"
    return t


if __name__ == "__main__":
    out = []
    for title, file in TABLES.items():
        df = pd.read_csv(R + file, dtype={"p_value": str})   # keep 2e notation
        if df.columns[0].startswith("Unnamed"):
            df = df.rename(columns={df.columns[0]: ""})
        if file == "silver_describe.csv":
            df = df.drop(columns=["id"])
        t = to_pretty(df, title)
        print(t, "\n")
        out.append(t.get_string())

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write("\n\n".join(out) + "\n")
