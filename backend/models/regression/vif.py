# python3 -m backend.models.regression.vif
"""
VIF checks multicollinearity: VIF = 1 / (1 - R2)
R2 = how well the other features predict this one
1 = no overlap, over 5 = some, over 10 = a problem
only numeric features, one hot cols always add to 1 so their VIF is infinite
(thats why lasso zeroed one carrier and one origin)
"""
import pandas as pd
from sklearn.linear_model import LinearRegression
from backend.pipeline.gold_obt import build_obt

SILVER_PATH = "data/silver/flights_clean.csv"
VIF_PATH = "reports/vif.csv"

COLS = ['distance', 'hour_sin', 'hour_cos', 'day_of_week_sin',
        'day_of_week_cos', 'month_sin', 'month_cos', 'dest_freq']

if __name__ == "__main__":
    X = build_obt(pd.read_csv(SILVER_PATH))[COLS]

    vif = {}
    for col in COLS:
        # predict this col from all the others
        others = X.drop(columns=col)
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        vif[col] = 1 / (1 - r2)

    vif = pd.Series(vif, name="vif").sort_values(ascending=False).round(2)
    vif.to_csv(VIF_PATH)
    print(vif)
