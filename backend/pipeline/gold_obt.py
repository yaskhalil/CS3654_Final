# python3 -m backend.pipeline.gold_obt
"""big table for models"""
import pandas as pd
import os

from backend.features.transform import encode_time, log_transform, encode_categoricals

# paths
SILVER_PATH = "data/silver/flights_clean.csv"
OBT_PATH = "data/gold/obt/flights_obt.csv"
DELAY_THRESHOLD = 15  # 15 min = late

# cheating cols
POST_TRAIN = ['dep_time', 'dep_delay', 'arr_time', 'arr_delay', 'air_time']
# dont need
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


# build
def build_obt(df):
    df = df.copy()
    # target
    df['is_delayed'] = (df['arr_delay'] > DELAY_THRESHOLD).astype(int)

    df = encode_time(df)
    df = log_transform(df, cols=['distance'], signed_cols=[])
    df = encode_categoricals(df)
    df = df.drop(columns = POST_TRAIN + DROP_COLS)
    print(f"OBT shape: {df.shape}, model delay rate: {df['is_delayed'].mean():.2f}")
    return df


def check_obt(df):
    # no nulls
    assert df.isnull().sum().sum() == 0

    # no cheating cols
    assert not set(POST_TRAIN) & set(df.columns)
    assert not set(DROP_COLS) & set(df.columns)


if __name__ == '__main__':
    df_silver = pd.read_csv(SILVER_PATH)
    obt = build_obt(df_silver)
    check_obt(obt)
    os.makedirs(os.path.dirname(OBT_PATH), exist_ok=True)
    obt.to_csv(OBT_PATH, index=False)
    print(f"OBT saved to {OBT_PATH}")




