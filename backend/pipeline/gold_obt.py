"""
This file will create the One-Big-Table for our machine learning
models. We will drop any columns that will be encoded and create a
target called is_delayed.
"""
# python3 -m backend.pipeline.gold_obt
import pandas as pd
import os

from backend.logger import logger
from backend.features.transform import encode_time, log_transform, encode_categoricals

# Set variables
SILVER_PATH = "data/silver/flights_clean.csv"
OBT_PATH = "data/gold/obt/flights_obt.csv"
DELAY_THRESHOLD = 15  # use 15 min as that's the standard cutoff via FAA

# Column dropping
# Post training columns
POST_TRAIN = ['dep_time', 'dep_delay', 'arr_time', 'arr_delay', 'air_time']
# Already Encoded or not needed
DROP_COLS = ['id',
             'name',
             'time_hour',
             'sched_dep_time',
             'hour',
             'day_of_week',
             'month',
             'sched_arr_time',
             'flight_freq',
             'tailnum_freq']


# Create the OBT
def build_obt(df):
    df = df.copy()
    # Create target then drop cols
    df['is_delayed'] = (df['arr_delay'] > DELAY_THRESHOLD).astype(int)

    df = encode_time(df)
    df = log_transform(df, cols=['distance'], signed_cols=[])  # signed cols used in normality and plots
    df, _ = encode_categoricals(df)
    df = df.drop(columns = POST_TRAIN + DROP_COLS)
    logger.info(f"OBT shape: {df.shape}, model delay rate: {df['is_delayed'].mean():.2f}")
    return df


def check_obt(df):
    # null values check
    assert df.isnull().sum().sum() == 0

    # removed any cols that could overfit model & unneeded is dropped
    assert not set(POST_TRAIN) & set(df.columns)
    assert not set(DROP_COLS) & set(df.columns)


if __name__ == '__main__':
    df_silver = pd.read_csv(SILVER_PATH)
    logger.info(f"Silver uploaded for OBT")
    obt = build_obt(df_silver)
    check_obt(obt)
    os.makedirs(os.path.dirname(OBT_PATH), exist_ok=True)
    obt.to_csv(OBT_PATH, index=False)
    logger.info(f"OBT saved to {OBT_PATH}")




