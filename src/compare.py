import glob, pathlib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threshold import find_spots, count_groups

rows = []
for p in sorted(glob.glob("data/images/*.png")):
    r = find_spots(p)
    g = count_groups(r["mask"])
    rows.append({"date": pathlib.Path(p).stem, "spots": r["count"], "groups": g,
                 "area_frac": r["area_px"] / r["disk_area_px"],
                 "est_sn": r["count"] + 10 * g})

mine = pd.DataFrame(rows)
mine["date"] = pd.to_datetime(mine["date"])
silso = pd.read_csv("data/silso/daily_sn.csv", parse_dates=["date"])
m = mine.merge(silso, on="date")
m.to_csv("data/compare.csv", index=False)

print("days compared:", len(m))
print("correlation:", round(m["est_sn"].corr(m["sn"]), 3))
print("mean absolute error:", round((m["est_sn"] - m["sn"]).abs().mean(), 1))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(m["date"], m["sn"], label="SILSO official")
ax[0].plot(m["date"], m["est_sn"], label="my estimate")
ax[0].legend()
ax[0].set_title("Over time")
ax[1].scatter(m["sn"], m["est_sn"], s=8)
ax[1].set_xlabel("SILSO official")
ax[1].set_ylabel("my estimate")
ax[1].set_title("Each day")
plt.tight_layout()
plt.savefig("data/compare_plot.png", dpi=110)