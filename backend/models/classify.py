# python3 -m backend.models.classify
"""
This file is an MLP classifier that predicts is_delayed from the OBT.
Also provides a confusion matrix and metrics like permutation importance.
"""
import os
import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.inspection import permutation_importance
from backend.logger import logger

OBT_PATH = "data/gold/obt/flights_obt.csv"
MODEL_PATH = "models/mlp.joblib"
SEED = 42
THRESHOLD = 0.25  # best F1 from CV (0.5 default only catches 18% of delays)

model = make_pipeline(StandardScaler(),
                      MLPClassifier(
                          hidden_layer_sizes=(64, 32),
                          early_stopping=True,
                          random_state=SEED))

if __name__ == "__main__":
    df = pd.read_csv(OBT_PATH)
    X, y = df.drop(columns="is_delayed"), df["is_delayed"]

    # Every row predicted by a model that never saw it
    proba = cross_val_predict(model, X, y, cv=StratifiedKFold(5,
                                                              shuffle=True,
                                                              random_state=SEED),
                              method="predict_proba")[:, 1]
    pred = (proba > THRESHOLD).astype(int)
    logger.info(f"Confusion matrix:\n{confusion_matrix(y, pred)}")
    logger.info(f"\n{classification_report(y, pred)}")

    # Final model for the dashboard + feature importance on held-out data
    X_train, X_test, y_train, y_test = train_test_split(X,
                                                        y,
                                                        test_size=0.2,
                                                        stratify=y,
                                                        random_state=SEED)
    model.fit(X_train, y_train)
    imp = permutation_importance(
        model,
        X_test[:10_000],
        y_test[:10_000],
        scoring="f1",
        random_state=SEED)

    logger.info(f"Top features:\n{pd.Series(imp.importances_mean, X.columns).nlargest(10)}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
