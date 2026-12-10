import pandas as pd
from sklearn.linear_model import LinearRegression

m = pd.read_csv("data/compare.csv", parse_dates=["date"]).sort_values("date")
train = m[m["date"] < "2025-07-01"]
test = m[m["date"] >= "2026-01-01"].copy()

def run(cols):
    model = LinearRegression().fit(train[cols], train["sn"])
    pred = model.predict(test[cols])
    err = (pred - test["sn"]).abs().mean()
    corr = pd.Series(pred, index=test.index).corr(test["sn"])
    print(f"{str(cols):45s} error: {err:5.1f}  correlation: {corr:.3f}")

run(["est_sn"])
run(["spots", "groups"])
run(["groups", "area_frac"])
run(["spots", "groups", "area_frac"])