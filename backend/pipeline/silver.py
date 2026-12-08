# python3 -m backend.pipeline.silver
"""clean the data (nulls = cancelled flights so drop them)"""
import os
import pandas as pd

BRONZE_PATH = "data/bronze/flights.csv"
SILVER_PATH = "data/silver/flights_clean.csv"
DROPS_PATH = "reports/silver_drops.csv"
HEAD_PATH = "reports/silver_head.csv"
DESCRIBE_PATH = "reports/silver_describe.csv"

DELETE_TIME_COLS = ['year', 'month', 'day', 'hour', 'minute']     # dont need
REQUIRED_COLS = ['dep_time', 'dep_delay', 'arr_time', 'arr_delay', 'air_time']  # null = cancelled
HHMM_COLS = ['dep_time', 'sched_dep_time', 'arr_time', 'sched_arr_time']


def valid_hhmm(s):
    return (s >= 0) & (s <= 2400) & (s % 100 < 60)


def clean(df):
    # count drops
    drops = {}

    # dupes
    n = len(df)
    df = df.drop_duplicates(subset = "id")
    drops["duplicates"] = n - len(df)

    # cancelled
    n = len(df)
    df = df.dropna(subset = REQUIRED_COLS)
    drops["missing (cancelled)"] = n - len(df)

    # bad values
    n = len(df)
    valid = (df["distance"] > 0) & (df["air_time"] > 0)
    for col in HHMM_COLS:
        valid &= valid_hhmm(df[col])
    df = df[valid]
    drops["invalid values"] = n - len(df)

    # drop cols
    df = df.drop(columns = DELETE_TIME_COLS)
    df[HHMM_COLS] = df[HHMM_COLS].astype(int)  # fix type
    return df.reset_index(drop = True), drops


if __name__ == "__main__":
    df, drops = clean(pd.read_csv(BRONZE_PATH))
    os.makedirs(os.path.dirname(SILVER_PATH), exist_ok = True)
    df.to_csv(SILVER_PATH, index = False)

    # save
    pd.Series(drops, name = "rows_dropped").to_csv(DROPS_PATH)
    df.head(10).to_csv(HEAD_PATH, index = False)
    df.describe().round(2).to_csv(DESCRIBE_PATH)
    print(f"Silver saved: {df.shape}, dropped: {drops}")
