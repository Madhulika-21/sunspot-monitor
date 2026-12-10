import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

m = pd.read_csv("data/compare.csv", parse_dates=["date"]).sort_values("date")
train = m[m["date"] < "2025-07-01"]
test = m[m["date"] >= "2026-01-01"].copy()

a, b = np.polyfit(train["est_sn"], train["sn"], 1)
print("calibration: official = %.2f x my_estimate + %.1f" % (a, b))

test["calibrated"] = a * test["est_sn"] + b
print("test days (2026):", len(test))
print("correlation (2026):", round(test["calibrated"].corr(test["sn"]), 3))
print("error before correction:", round((test["est_sn"] - test["sn"]).abs().mean(), 1))
print("error after correction:", round((test["calibrated"] - test["sn"]).abs().mean(), 1))
print("error if we always guess the average:", round((train["sn"].mean() - test["sn"]).abs().mean(), 1))

r7 = test.set_index("date")[["sn", "calibrated"]].rolling(7, min_periods=4).mean()
print("correlation (7-day average):", round(r7["calibrated"].corr(r7["sn"]), 3))

plt.figure(figsize=(10, 4))
plt.plot(test["date"], test["sn"], label="SILSO official")
plt.plot(test["date"], test["calibrated"], label="my corrected estimate")
plt.legend()
plt.title("2026, days the correction never saw")
plt.tight_layout()
plt.savefig("data/calibrated_2026.png", dpi=110)