# python3 -m backend.pipeline.random_bias
"""
Sampling, shuffling and train/test split for the classifiers.

Possible sources of bias:
- only NYC airports (EWR, JFK, LGA) in 2013 so results may not generalize to other airports/years
- cancelled flights were dropped in silver which are probably the worst delays (survivorship)
- classes are unbalanced (~24% delayed) so we stratify to keep that rate in train and test
- big carriers (UA, B6, EV) have way more flights so they dominate the sample

Fix: random sample + shuffle + stratified split with a set seed so its repeatable
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

OBT_PATH = "data/gold/obt/flights_obt.csv"
TRAIN_PATH = "data/gold/split/train.csv"
TEST_PATH = "data/gold/split/test.csv"
CHECK_PATH = "reports/split_check.csv"

SAMPLE = 20000   # KNN is to slow on all 327k rows
SEED = 42

if __name__ == "__main__":
    df = pd.read_csv(OBT_PATH)

    # random sample, df.sample also shuffles the rows
    sample = df.sample(SAMPLE, random_state=SEED)

    # stratify keeps same delayed % in both
    train, test = train_test_split(sample,
                                   test_size=0.2,
                                   stratify=sample["is_delayed"],
                                   random_state=SEED)

    # check if the split is biased, delay rate should be the same in all 3
    check = pd.Series({"full": df["is_delayed"].mean(),
                       "train": train["is_delayed"].mean(),
                       "test": test["is_delayed"].mean()}, name="delay_rate").round(2)

    os.makedirs(os.path.dirname(TRAIN_PATH), exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    check.to_csv(CHECK_PATH)
    print(check)
