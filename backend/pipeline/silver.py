# python3 -m backend.pipeline.silver
"""
Cleaning Basics include:
- duplicate drops
- unneeded time cols
- negative values for distance and air time
"""
import os
import pandas as pd
from backend.logger import logger

BRONZE_PATH = "data/bronze/flights.csv"
SILVER_PATH = "data/silver/flights_clean.csv"

DELETE_TIME_COLS = ['year', 'month', 'day', 'hour', 'minute']     # already in time_hour
REQUIRED_COLS = ['dep_time', 'dep_delay', 'arr_time', 'arr_delay', 'air_time']  # null = cancelled/diverted
HHMM_COLS = ['dep_time', 'sched_dep_time', 'arr_time', 'sched_arr_time']


def valid_hhmm(s):
    return (s >= 0) & (s <= 2400) & (s % 100 < 60)


def clean(df):

    # Delete duplicates
    n = len(df)
    df = df.drop_duplicates(subset = "id")
    logger.info(f"Duplicate ids dropped: {n - len(df)}")

    # Delete canceled flights and reset n
    n = len(df)
    df = df.dropna(subset = REQUIRED_COLS)
    logger.info(f"Cancelled rows dropped: {n - len(df)}")

    # Reset n and remove invalid (negatives)
    n = len(df)
    valid = (df["distance"] > 0) & (df["air_time"] > 0)
    for col in HHMM_COLS:
        valid &= valid_hhmm(df[col])
    df = df[valid]
    logger.info(f"Invalid rows dropped: {n - len(df)}")

    # delete time cols
    df = df.drop(columns = DELETE_TIME_COLS)
    df[HHMM_COLS] = df[HHMM_COLS].astype(int)       # floats only because of the dropped nulls
    logger.info(f"Rows out: {len(df)}")
    return df.reset_index(drop = True)


if __name__ == "__main__":
    df = clean(pd.read_csv(BRONZE_PATH))
    os.makedirs(os.path.dirname(SILVER_PATH), exist_ok = True)
    df.to_csv(SILVER_PATH, index = False)
    logger.info("Silver layer created successfully.")
