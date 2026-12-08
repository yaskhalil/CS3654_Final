# python3 -m backend.models.reduction.outliers
"""
Outlier detection + removal with IQR on arr_delay
outlier = below Q1 - 1.5*IQR or above Q3 + 1.5*IQR
these are real big delays not data errors, so we only remove them here
to show the effect, the models still use every flight
"""
import pandas as pd

SILVER_PATH = "data/silver/flights_clean.csv"
REPORT_PATH = "reports/outliers.csv"

if __name__ == "__main__":
    delay = pd.read_csv(SILVER_PATH)["arr_delay"]

    q1, q3 = delay.quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    clean = delay[delay.between(low, high)]   # removal

    report = pd.Series({"low_bound": low, "high_bound": high,
                        "outliers": len(delay) - len(clean),
                        "pct_removed": (1 - len(clean) / len(delay)) * 100,
                        "mean_before": delay.mean(), "mean_after": clean.mean(),
                        "std_before": delay.std(), "std_after": clean.std()}, name="value").round(2)

    report.to_csv(REPORT_PATH)
    print(report)
