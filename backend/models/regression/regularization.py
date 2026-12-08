# python3 -m backend.models.regression.regularization
"""lasso, ridge, elastic net"""
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV, ElasticNetCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from backend.pipeline.gold_obt import build_obt

SILVER_PATH = "data/silver/flights_clean.csv"
COEF_PATH = "reports/regression_coefs.csv"
SCORES_PATH = "reports/regression_scores.csv"
PRED_PATH = "reports/regression_pred.csv"
SEED = 42

MODELS = {"lasso": LassoCV(cv=5, random_state=SEED),
          "ridge": RidgeCV(alphas=[0.1, 1, 10, 100]),
          "elastic_net": ElasticNetCV(l1_ratio=0.5, cv=5, random_state=SEED)}

if __name__ == "__main__":
    # load
    silver = pd.read_csv(SILVER_PATH)
    X = build_obt(silver).drop(columns="is_delayed")
    y = silver["arr_delay"]

    # split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # run models
    coefs, scores = {}, []
    for name, reg in MODELS.items():
        # train
        model = make_pipeline(StandardScaler(), reg).fit(X_train, y_train)
        pred = model.predict(X_test)
        coefs[name] = model[-1].coef_
        scores.append({"model": name, "alpha": model[-1].alpha_,
                       "r2": r2_score(y_test, pred), "mae": mean_absolute_error(y_test, pred)})

    # fit sample (elastic net ran last)
    fit = pd.DataFrame({"actual": y_test, "predicted": pred}).sample(2000, random_state=SEED).round(2)

    coefs = pd.DataFrame(coefs, index=X.columns).round(2)
    scores = pd.DataFrame(scores).round(2)

    # save
    coefs.to_csv(COEF_PATH)
    scores.to_csv(SCORES_PATH, index=False)
    fit.to_csv(PRED_PATH, index=False)
    print(scores)
    print(coefs)
