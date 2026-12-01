# python3 -m backend.models.pca
"""
PCA model on quantitative silver data.
Will represent data in fewer dimensions.
Will feed into DBSCAN and dashboard.
"""
import os
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from backend.logger import logger
from backend.features.transform import encode_time, log_transform

# Set paths
SILVER_PATH = "data/silver/flights_clean.csv"
PCA_PATH = "data/gold/pca/flights_pca.csv"
REPORT_PATH = "reports/pca_report.csv"

# Numerical cols for PCA
FEATURES = ['dep_delay', 'arr_delay', 'air_time', 'distance', 'hour_sin', 'hour_cos']
# Kept so the dashboard can filter/color points
KEEP_COLS = ['id', 'carrier', 'origin', 'dest']

if __name__ == "__main__":
    # Load silver, add hours sin/cos, log transform
    df = log_transform(encode_time(pd.read_csv(SILVER_PATH)))

    # Scale so distance doesn't dominate
    X = StandardScaler().fit_transform(df[FEATURES])
    # Keep enough PCs for 90% of the variance
    pca = PCA(n_components = 0.90).fit(X)
    names = [f"PC{i + 1}" for i in range(pca.n_components_)]

    # Which features build each PC (.T flips so features are rows)
    report = pd.DataFrame(pca.components_.T, index = FEATURES, columns = names)
    # How much variance each PC explains
    report.loc['variance_explained'] = pca.explained_variance_ratio_
    logger.info(f"\n{report.round(2)}")

    # Save PC values per flight for DBSCAN + dashboard
    out = pd.concat([df[KEEP_COLS], pd.DataFrame(pca.transform(X), columns = names)], axis = 1)
    os.makedirs(os.path.dirname(PCA_PATH), exist_ok = True)
    out.to_csv(PCA_PATH, index = False)
    report.to_csv(REPORT_PATH)
    logger.info(f"PCA saved to {PCA_PATH}")
