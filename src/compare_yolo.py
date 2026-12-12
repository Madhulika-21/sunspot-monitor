import pandas as pd
from sklearn.linear_model import LinearRegression

silso = pd.read_csv("data/silso/daily_sn.csv", parse_dates=["date"])
cv = pd.read_csv("data/compare.csv", parse_dates=["date"])[["date", "spots", "groups"]]
yo = pd.read_csv("data/yolo_predictions.csv", parse_dates=["date"])

d = (yo.merge(cv.rename(columns={"spots": "spots_cv", "groups": "groups_cv"}), on="date")
       .merge(silso[["date", "sn"]], on="date"))
fit = d[d["split"] == "val"]
test = d[d["split"] == "test"]
print("fit days (late 2025):", len(fit), "  test days (2026):", len(test))

def run(name, cols):
    model = LinearRegression().fit(fit[cols], fit["sn"])
    pred = model.predict(test[cols])
    err = (pred - test["sn"]).abs().mean()
    corr = pd.Series(pred, index=test.index).corr(test["sn"])
    print(f"{name:24s} error: {err:5.1f}   correlation: {corr:.3f}")

run("OpenCV rule", ["spots_cv", "groups_cv"])
for c in [15, 25, 40]:
    run(f"YOLO, sure at {c}%", [f"spots_{c}", f"groups_{c}"])
run("OpenCV + YOLO (25%)", ["spots_cv", "groups_cv", "spots_25", "groups_25"])
print("error if we always guess the average:", round((fit["sn"].mean() - test["sn"]).abs().mean(), 1))