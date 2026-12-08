# python3 -m backend.stats.stat_test
"""t-test and f-test"""
import pandas as pd
from scipy import stats

SILVER_PATH = "data/silver/flights_clean.csv"
RESULTS_PATH = "reports/stat_tests.csv"
ALPHA = 0.05

if __name__ == "__main__":
    df = pd.read_csv(SILVER_PATH)

    # t-test
    ewr = df.loc[df["origin"] == "EWR", "arr_delay"]
    jfk = df.loc[df["origin"] == "JFK", "arr_delay"]
    t, t_p = stats.ttest_ind(ewr, jfk, equal_var=False)

    # f-test
    groups = [g["arr_delay"] for _, g in df.groupby("carrier")]
    f, f_p = stats.f_oneway(*groups)

    # results
    results = pd.DataFrame([
        {"test": "t-test", "H0": "EWR mean delay = JFK mean delay",
         "H1": "EWR mean delay != JFK mean delay", "statistic": t, "p_value": f"{t_p:.2e}"},
        {"test": "F-test", "H0": "all carriers have the same mean delay",
         "H1": "at least one carrier is different", "statistic": f, "p_value": f"{f_p:.2e}"},
    ])
    results["conclusion"] = ["reject H0" if p < ALPHA else "fail to reject H0" for p in [t_p, f_p]]
    results["statistic"] = results["statistic"].round(2)

    # save
    results.to_csv(RESULTS_PATH, index=False)
    print(results)
