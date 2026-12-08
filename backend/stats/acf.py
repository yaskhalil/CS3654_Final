# python3 -m backend.stats.acf
"""
ACF of the daily mean arr_delay (365 days, no gaps).
hourly has gaps at night when theres no flights so daily is cleaner.
bars outside the +-1.96/sqrt(n) band are significant (thats the correlogram)
"""
import numpy as np
import pandas as pd

SILVER_PATH = "data/silver/flights_clean.csv"
SERIES_PATH = "reports/daily_delay.csv"
ACF_PATH = "reports/acf.csv"
LAGS = 30

if __name__ == "__main__":
    df = pd.read_csv(SILVER_PATH)

    # avg delay per day
    daily = df.groupby(pd.to_datetime(df["time_hour"]).dt.date)["arr_delay"].mean()

    # correlation of the series with itself shifted by each lag
    acf = pd.DataFrame({"lag": range(LAGS + 1),
                        "acf": [daily.autocorr(lag) for lag in range(LAGS + 1)]})
    acf["band"] = 1.96 / np.sqrt(len(daily))
    acf = acf.round(2)

    daily.round(2).to_csv(SERIES_PATH)
    acf.to_csv(ACF_PATH, index=False)
    print(acf)
