# python3 -m backend.models.regression
"""
Elastic Net regression predicting arr_delay (minutes)
CV picks the L1/L2 mix and pentalty strength
"""
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from backend.logger import logger
from backend.pipeline.gold_obt import build_obt

SILVER_PATH = "data/silver/flights_clean.csv"
COEF_PATH = "reports/elastic_net_coefs.csv"
SEED = 42

if __name__ == "__main__":
    silver = pd.read_csv(SILVER_PATH)
    X = build_obt(silver).drop(columns= "is_delayed")
    y = silver["arr_delay"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    model = make_pipeline(StandardScaler(),
                          ElasticNetCV(l1_ratio = [0.1, 0.5, 0.9, 1],
                                       cv = 5,
                                       random_state=SEED))
    model.fit(X_train, y_train)
    net = model[-1]
    logger.info(f"Best alpha: {net.alpha_:.4f}, best l1_ratio: {net.l1_ratio_}")
    pred = model.predict(X_test)
    logger.info(f"R2: {r2_score(y_test, pred):.3f}, MAE: {mean_absolute_error(y_test, pred):.1f} min")

    coefs = pd.Series(net.coef_, X.columns, name="coef").sort_values()
    logger.info(f"\n{coefs.round(2)}")
    coefs.to_csv(COEF_PATH)