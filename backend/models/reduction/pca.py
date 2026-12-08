# python3 -m backend.models.reduction.pca
"""pca"""
import os
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from backend.features.transform import encode_time, log_transform

SILVER_PATH = "data/silver/flights_clean.csv"
PCA_PATH = "data/gold/pca/flights_pca.csv"
REPORT_PATH = "reports/pca_report.csv"

FEATURES = ['dep_delay', 'arr_delay', 'air_time', 'distance', 'hour_sin', 'hour_cos']
KEEP_COLS = ['id', 'carrier', 'origin', 'dest']   # for dashboard

if __name__ == "__main__":
    df = log_transform(encode_time(pd.read_csv(SILVER_PATH)))
    X = StandardScaler().fit_transform(df[FEATURES])   # scale

    # run pca
    pca = PCA().fit(X)
    report = pd.DataFrame({"variance": pca.explained_variance_ratio_,
                           "cumulative": pca.explained_variance_ratio_.cumsum(),
                           "singular_value": pca.singular_values_},
                          index=[f"PC{i + 1}" for i in range(len(FEATURES))])
    report["condition_number"] = pca.singular_values_[0] / pca.singular_values_[-1]

    # keep 90%
    k = (report["cumulative"] < 0.90).sum() + 1
    pcs = pd.DataFrame(pca.transform(X)[:, :k], columns=report.index[:k])

    # save
    os.makedirs(os.path.dirname(PCA_PATH), exist_ok=True)
    pd.concat([df[KEEP_COLS], pcs], axis=1).to_csv(PCA_PATH, index=False)
    report.round(2).to_csv(REPORT_PATH)
    print(report.round(2))
