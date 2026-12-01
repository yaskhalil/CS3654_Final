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
MATRIX_PATH = "reports/mlp_confusion_matrix.csv"
METRICS_PATH = "reports/mlp_metrics.csv"
IMPORTANCE_PATH = "reports/mlp_importance.csv"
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
    # Confusion matrix
    matrix = pd.DataFrame(confusion_matrix(y, pred),
                          index=['acc_on_time', 'acc_delayed'],
                          columns=['pred_on_time', 'pred_delayed'])
    # Metrics
    metrics = pd.DataFrame(classification_report(y, pred, output_dict=True)).T
    logger.info(f"Confusion Matrix:\n{matrix.round(3)}")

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

    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    logger.info(f"Top features:\n{importance.head(10)}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    matrix.to_csv(MATRIX_PATH)
    metrics.to_csv(METRICS_PATH)
    importance.to_csv(IMPORTANCE_PATH)
