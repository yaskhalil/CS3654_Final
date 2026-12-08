# python3 -m backend.stats.acf
"""acf of daily delay"""
import numpy as np
import pandas as pd

SILVER_PATH = "data/silver/flights_clean.csv"
SERIES_PATH = "reports/daily_delay.csv"
ACF_PATH = "reports/acf.csv"
LAGS = 30

if __name__ == "__main__":
    df = pd.read_csv(SILVER_PATH)

    # daily avg
    daily = df.groupby(pd.to_datetime(df["time_hour"]).dt.date)["arr_delay"].mean()

    # acf
    acf = pd.DataFrame({"lag": range(LAGS + 1),
                        "acf": [daily.autocorr(lag) for lag in range(LAGS + 1)]})
    # band
    acf["band"] = 1.96 / np.sqrt(len(daily))
    acf = acf.round(2)

    # save
    daily.round(2).to_csv(SERIES_PATH)
    acf.to_csv(ACF_PATH, index=False)
    print(acf)
