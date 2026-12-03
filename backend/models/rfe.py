# python3 -m backend.models.rfe
"""
Implementation of Recursive Feature Elimination on the OBT
Ranks the features then removes the weakest ones.
Uses Logistic regression has no feature weights.
Using RFECV so we don't need to manually select # of features to eliminate.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import RFECV
from backend.logger import logger


# Paths
OBT_PATH = "data/gold/obt/flights_obt.csv"
RANKING_PATH = "reports/rfe_ranking.csv"
SCORES_PATH = "reports/rfe_scores.csv"

SAMPLE = 50000
SEED = 42

if __name__ == "__main__":
    # Load OBT
    df = pd.read_csv(OBT_PATH).sample(SAMPLE, random_state=SEED)
    X,y = df.drop(columns = "is_delayed"), df["is_delayed"]

    # Scale weights to compare
    X_scaled = StandardScaler().fit_transform(X)

    # Balance weights
    rfe = RFECV(LogisticRegression(class_weight= "balanced", max_iter=1000),
                cv = StratifiedKFold(n_splits=10, random_state=SEED, shuffle=True),
                scoring="f1") # preserve 24% delayed class
    rfe.fit(X_scaled, y)

    # Rank 1 = kept and higher will be removed
    ranking = pd.Series(rfe.ranking_, X.columns, name = "rank").sort_values()
    logger.info(f"\n{ranking}")

    # F1 for each number of features
    scores = pd.DataFrame({"n_features": range(1, len(X.columns) + 1),
                           "f1": rfe.cv_results_["mean_test_score"]})
    ranking.to_csv(RANKING_PATH)
    scores.to_csv(SCORES_PATH)
    logger.info(f"RFE saved")

