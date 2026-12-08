# python3 -m backend.stats.similarity
"""
Statistics + similarity on silver numeric cols.
- covariance: how cols move together (raw units so hard to compare)
- pearson: same thing but scaled -1 to 1
- distances: how different each origin airport is using its average flight
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

SILVER_PATH = "data/silver/flights_clean.csv"
COV_PATH = "reports/covariance.csv"
CORR_PATH = "reports/pearson_corr.csv"
DIST_PATH = "reports/origin_distances.csv"

COLS = ['dep_delay', 'arr_delay', 'air_time', 'distance']

if __name__ == "__main__":
    df = pd.read_csv(SILVER_PATH)

    cov = df[COLS].cov().round(2)
    corr = df[COLS].corr(method="pearson").round(2)

    # scale first so distance doesnt dominate, then avg flight per airport
    z = pd.DataFrame(StandardScaler().fit_transform(df[COLS]), columns=COLS)
    origins = z.groupby(df["origin"]).mean()

    # distance between every pair of airports
    dist = pd.concat({m: pd.DataFrame(pairwise_distances(origins, metric=m),
                                      index=origins.index, columns=origins.index)
                      for m in ["euclidean", "manhattan", "cosine"]}).round(2)

    cov.to_csv(COV_PATH)
    corr.to_csv(CORR_PATH)
    dist.to_csv(DIST_PATH)
    print(corr)
    print(dist)
