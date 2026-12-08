# python3 -m backend.stats.normality
"""is it normal (skew + qq r, before and after log)"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from backend.features.transform import log_transform, LOG_COLS, SIGNED_LOG_COLS

SILVER_PATH = "data/silver/flights_clean.csv"
RESULTS_PATH = "reports/normality_results.csv"
FIG_PATH = "backend/stats/figures/normality_qq_slide.png"
COLS = SIGNED_LOG_COLS + LOG_COLS
COLOR = "#E4572E"


def check_column(x):
    # tests
    x = x.dropna()
    _, (_, _, qq_r) = stats.probplot(x, dist="norm")
    return {"skew": stats.skew(x), "qq_r": qq_r}


def run_normality(df, stage, cols=COLS):
    # all cols
    rows = [{"column": col, "stage": stage, **check_column(df[col])} for col in cols]
    return pd.DataFrame(rows)


def plot_qq(df, cols, titles, path):
    # qq plot
    fig, axes = plt.subplots(1, len(cols), figsize = (10, 5))
    for ax, col, title in zip(axes, cols, titles):
        (theory, observed), (slope, intercept, r) = stats.probplot(df[col].dropna(), dist = "norm")
        step = max(len(theory) // 2000, 1)  # less points
        ax.scatter(theory[::step], observed[::step], s=8, color=COLOR, alpha=0.6, label="flights")
        ends = np.array([theory.min(), theory.max()])
        ax.plot(ends, slope * ends + intercept, color="black", lw=1.2, label="normal line")
        ax.legend()
        ax.set_title(f"{col}: {title}\nQ-Q r = {r:.2f}", loc="left", fontsize=15, fontweight="bold")
        ax.set_xlabel("Theoretical normal quantiles", fontsize=12)
        ax.set_ylabel("Observed (after log)", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, alpha=0.4)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(SILVER_PATH)
    df_log = log_transform(df)

    results = pd.concat([run_normality(df, "raw"), run_normality(df_log, "log")], ignore_index=True)
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    results.round(2).to_csv(RESULTS_PATH, index=False)

    plot_qq(df_log, ["air_time", "arr_delay"], ["much closer to normal", "two humps"], FIG_PATH)
    print(results.round(2).to_string(index=False))
