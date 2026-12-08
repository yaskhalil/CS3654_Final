"""encode stuff"""
import numpy as np
import pandas as pd

LOG_COLS = ['distance', 'air_time']
SIGNED_LOG_COLS = ['dep_delay', 'arr_delay']      # has negatives
LOW_CARD_COLS = ['carrier', 'origin']             # one-hot
HIGH_CARD_COLS = ['flight', 'tailnum', 'dest']    # too many

def encode_time(df):
    # time to sin/cos
    df = df.copy()
    t = pd.to_datetime(df['time_hour'])
    df["hour"] = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    df["month"] = t.dt.month

    for col, values, period in [("hour", df["hour"], 24),
                                ("day_of_week", df["day_of_week"], 7),
                                ("month", df["month"]-1, 12)]:
        df[f"{col}_sin"] = np.sin(2 * np.pi * values / period)
        df[f"{col}_cos"] = np.cos(2 * np.pi * values / period)

    return df

def log_transform(df, cols = LOG_COLS, signed_cols = SIGNED_LOG_COLS):
    # log
    df = df.copy()
    for col in cols:
        df[col] = np.log1p(df[col])
    for col in signed_cols:
        df[col] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
    return df

def encode_categoricals(df, low_cols = LOW_CARD_COLS, high_cols = HIGH_CARD_COLS):
    # encode
    df = df.copy()
    for col in high_cols:
        df[f"{col}_freq"] = df[col].map(df[col].value_counts(normalize=True))
    df = df.drop(columns=high_cols)

    df = pd.get_dummies(df, columns=low_cols, dtype=int)
    return df
