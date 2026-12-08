# python3 -m backend.models.clustering.cluster
"""kmeans and gmm"""
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

PCA_PATH = "data/gold/pca/flights_pca.csv"
CLUSTER_PATH = "data/gold/clusters/flights_clusters.csv"
SCORES_PATH = "reports/cluster_scores.csv"

SAMPLE = 20000
SEED = 42

if __name__ == "__main__":
    df = pd.read_csv(PCA_PATH).sample(SAMPLE, random_state=SEED)
    X = df.filter(like="PC").values

    # try k
    scores = []
    for k in range(2, 7):
        km = KMeans(k, random_state=SEED).fit_predict(X)
        gmm = GaussianMixture(k, random_state=SEED).fit_predict(X)
        scores.append({"k": k,
                       "kmeans_silhouette": silhouette_score(X, km, sample_size=5000, random_state=SEED),
                       "gmm_silhouette": silhouette_score(X, gmm, sample_size=5000, random_state=SEED)})
    scores = pd.DataFrame(scores).round(2)
    best_k = int(scores.loc[scores["kmeans_silhouette"].idxmax(), "k"])

    # run models
    df["kmeans"] = KMeans(best_k, random_state=SEED).fit_predict(X)
    df["gmm"] = GaussianMixture(best_k, random_state=SEED).fit_predict(X)

    # save
    os.makedirs(os.path.dirname(CLUSTER_PATH), exist_ok=True)
    df.to_csv(CLUSTER_PATH, index=False)
    scores.to_csv(SCORES_PATH, index=False)
    print(scores)
    print(f"best k: {best_k}")
