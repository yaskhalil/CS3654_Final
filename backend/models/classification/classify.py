# python3 -m backend.models.classification.classify
"""
KNN, decision tree, naive bayes and LDA predicting is_delayed
all trained on the random_bias split and compared on the test set
best F1 gets saved for the dashboard predict tab
"""
import os
import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

TRAIN_PATH = "data/gold/split/train.csv"
TEST_PATH = "data/gold/split/test.csv"
COMPARE_PATH = "reports/classifier_compare.csv"
MODEL_PATH = "models/best_classifier.joblib"
SEED = 42

# KNN uses distance so it needs scaling, the rest dont care
MODELS = {"knn": make_pipeline(StandardScaler(), KNeighborsClassifier()),
          "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
          "naive_bayes": GaussianNB(),
          "lda": LinearDiscriminantAnalysis()}

if __name__ == "__main__":
    train, test = pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)
    X_train, y_train = train.drop(columns="is_delayed"), train["is_delayed"]
    X_test, y_test = test.drop(columns="is_delayed"), test["is_delayed"]

    rows = []
    for name, model in MODELS.items():
        pred = model.fit(X_train, y_train).predict(X_test)
        rows.append({"model": name,
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred)})
    compare = pd.DataFrame(rows).round(2).sort_values("f1", ascending=False)

    # save the best one for the predict tab
    best = compare.iloc[0]["model"]
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(MODELS[best], MODEL_PATH)

    compare.to_csv(COMPARE_PATH, index=False)
    print(compare)
    print(f"best: {best}")
