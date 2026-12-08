# python3 -m backend.pipeline.random_bias
"""
split data for models

bias:
- only nyc 2013
- cancelled flights gone
- way more on time than late
- big airlines show up more
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

OBT_PATH = "data/gold/obt/flights_obt.csv"
TRAIN_PATH = "data/gold/split/train.csv"
TEST_PATH = "data/gold/split/test.csv"
CHECK_PATH = "reports/split_check.csv"

SAMPLE = 20000   # knn slow
SEED = 42

if __name__ == "__main__":
    df = pd.read_csv(OBT_PATH)

    # grab random rows
    sample = df.sample(SAMPLE, random_state=SEED)

    # split
    train, test = train_test_split(sample,
                                   test_size=0.2,
                                   stratify=sample["is_delayed"],
                                   random_state=SEED)

    # check late %
    check = pd.Series({"full": df["is_delayed"].mean(),
                       "train": train["is_delayed"].mean(),
                       "test": test["is_delayed"].mean()}, name="delay_rate").round(2)

    # save
    os.makedirs(os.path.dirname(TRAIN_PATH), exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    check.to_csv(CHECK_PATH)
    print(check)
