# python3 -m backend.models.dbscan
"""
DBSCAN clustering and outlier detection.
Data from PCA results
Cluster -1 is noisy data
"""
import os
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from backend.logger import logger

# Set paths
PCA_PATH = "data/gold/pca/flights_pca.csv"
DBSCAN_PATH = "data/gold/dbscan/flights_dbscan.csv"
SCORES_PATH = "reports/dbscan_eps_scores.csv"

SAMPLE = 20000
MIN_SAMPLES = 8
EPS_ATTEMPTS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SEED = 42

# First find EPS score to use
def score_eps(X, eps):
    # Set up DBSCAN and scoring for EPS
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X)
    clustered = labels != -1 # remove noise
    n_clusters = len(set(labels[clustered]))
    score = silhouette_score(X[clustered],
                             labels[clustered],
                             sample_size=5000,
                             random_state=SEED) if n_clusters > 1 else -1
    return {"eps": eps, "clusters": n_clusters, "noise": (labels == -1).mean(), "silhouette": score}

if __name__ == "__main__":
    # Load PCA results and find best DBSCAN
    df = pd.read_csv(PCA_PATH).sample(SAMPLE, random_state=SEED)
    X = df.filter(like = "PC").values
    scores = pd.DataFrame([score_eps(X, eps) for eps in EPS_ATTEMPTS])
    best_eps = scores.loc[scores["silhouette"].idxmax(), "eps"]
    logger.info(f"Best eps: {best_eps}")

    # Run tuned DBSCAN and save results to cluster
    df["cluster"] = DBSCAN(eps=best_eps, min_samples=MIN_SAMPLES).fit_predict(X)
    logger.info(f"DBSCAN results: {df['cluster'].value_counts()}")

    #save results
    os.makedirs(os.path.dirname(DBSCAN_PATH), exist_ok=True)
    df.to_csv(DBSCAN_PATH, index=False)
    scores.to_csv(SCORES_PATH, index=False)
    logger.info(f"DBSCAN saved to {DBSCAN_PATH}")