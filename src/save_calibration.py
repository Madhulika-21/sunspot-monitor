import json, pathlib
import pandas as pd
from sklearn.linear_model import LinearRegression

m = pd.read_csv("data/compare.csv", parse_dates=["date"]).sort_values("date")
train = m[m["date"] < "2025-07-01"]
model = LinearRegression().fit(train[["spots", "groups"]], train["sn"])

cal = {"model": "opencv-v1",
       "w_spots": float(model.coef_[0]),
       "w_groups": float(model.coef_[1]),
       "intercept": float(model.intercept_)}
pathlib.Path("models").mkdir(exist_ok=True)
pathlib.Path("models/calibration.json").write_text(json.dumps(cal, indent=2))
print(cal)