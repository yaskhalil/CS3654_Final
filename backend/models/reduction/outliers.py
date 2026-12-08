# python3 -m backend.models.reduction.outliers
"""find outliers"""
import pandas as pd

SILVER_PATH = "data/silver/flights_clean.csv"
REPORT_PATH = "reports/outliers.csv"

if __name__ == "__main__":
    delay = pd.read_csv(SILVER_PATH)["arr_delay"]

    # iqr
    q1, q3 = delay.quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    clean = delay[delay.between(low, high)]   # remove

    # results
    report = pd.Series({"low_bound": low, "high_bound": high,
                        "outliers": len(delay) - len(clean),
                        "pct_removed": (1 - len(clean) / len(delay)) * 100,
                        "mean_before": delay.mean(), "mean_after": clean.mean(),
                        "std_before": delay.std(), "std_after": clean.std()}, name="value").round(2)

    # save
    report.to_csv(REPORT_PATH)
    print(report)
