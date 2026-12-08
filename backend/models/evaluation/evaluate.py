# python3 -m backend.models.evaluation.evaluate
"""cv, roc, confusion matrix"""
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from backend.models.classification.classify import MODELS, TRAIN_PATH, TEST_PATH, SEED

SCORES_PATH = "reports/eval_scores.csv"
ROC_PATH = "reports/roc_curves.csv"

if __name__ == "__main__":
    # load
    train, test = pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)
    X_train, y_train = train.drop(columns="is_delayed"), train["is_delayed"]
    X_test, y_test = test.drop(columns="is_delayed"), test["is_delayed"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # run models
    scores, curves = [], []
    for name, model in MODELS.items():
        # cv
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

        # roc
        proba = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr}))

        # confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, model.predict(X_test)).ravel()
        scores.append({"model": name, "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
                       "test_auc": roc_auc_score(y_test, proba),
                       "tn": tn, "fp": fp, "fn": fn, "tp": tp})

    # save
    scores = pd.DataFrame(scores).round(2)
    scores.to_csv(SCORES_PATH, index=False)
    pd.concat(curves).round(2).to_csv(ROC_PATH, index=False)
    print(scores)
