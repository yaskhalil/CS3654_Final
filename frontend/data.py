"""Shared project data and report loading for the dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SILVER = ROOT / "data" / "silver" / "flights_clean.csv"
BRONZE = ROOT / "data" / "bronze" / "flights.csv"


def load_flights():
    if SILVER.exists():
        df = pd.read_csv(SILVER)
    else:
        df = pd.read_csv(BRONZE)
        df = df.drop_duplicates(subset="id")
        df = df.dropna(subset=["dep_time", "dep_delay", "arr_time", "arr_delay", "air_time"])
        valid = (df["distance"] > 0) & (df["air_time"] > 0)
        for col in ["dep_time", "sched_dep_time", "arr_time", "sched_arr_time"]:
            valid &= df[col].between(0, 2400) & (df[col] % 100 < 60)
        df = df.loc[valid].copy()
        df = df.drop(columns=[c for c in ["year", "month", "day", "hour", "minute"] if c in df])
        for col in ["dep_time", "sched_dep_time", "arr_time", "sched_arr_time"]:
            df[col] = df[col].astype(int)
        df = df.reset_index(drop=True)
    timestamp = pd.to_datetime(df["time_hour"], errors="coerce")
    df["month"] = timestamp.dt.month
    df["day_of_week"] = timestamp.dt.dayofweek
    df["hour"] = timestamp.dt.hour
    df["date"] = timestamp.dt.date.astype(str)
    return df


DATA = load_flights()
NUMERIC_COLUMNS = sorted(c for c in DATA.select_dtypes(include=np.number).columns if c != "id")
CATEGORICAL_COLUMNS = sorted(c for c in DATA.select_dtypes(include=["object", "category"]).columns if c != "time_hour")
REPORT_FILES = {
    "acf": "acf.csv", "regression_scores": "regression_scores.csv",
    "regression_coefs": "regression_coefs.csv", "roc": "roc_curves.csv",
    "evaluation": "eval_scores.csv", "classifiers": "classifier_compare.csv",
    "pca": "pca_report.csv", "clusters": "cluster_scores.csv",
    "correlation": "pearson_corr.csv", "covariance": "covariance.csv",
    "distances": "origin_distances.csv", "tests": "stat_tests.csv",
    "vif": "vif.csv", "outliers": "outliers.csv", "split": "split_check.csv",
}


def report(name, **kwargs):
    path = REPORTS / REPORT_FILES[name]
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)


def nice(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)
