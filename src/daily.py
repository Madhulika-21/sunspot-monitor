import os, json, pathlib, datetime as dt
import certifi, requests
import numpy as np, pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from get_images import fetch
from threshold import find_spots, count_groups

load_dotenv()
db = MongoClient(os.environ["MONGODB_URI"], tlsCAFile=certifi.where(),
                 serverSelectionTimeoutMS=20000)["sunspot"]
cal = json.loads(pathlib.Path("models/calibration.json").read_text())
rm = json.loads(pathlib.Path("models/risk_model.json").read_text())
now = dt.datetime.utcnow()
today = now.date().isoformat()
t_img = pd.Timestamp(f"{today}T{rm['image_hour_utc']:02d}:00:00Z")      # the image time the model expects

# 1. today's 12:00 UTC image, counted by your own detector
try:
    img = fetch(today)
    if img is None:
        raise RuntimeError("image download failed")
    r = find_spots(img)
    g = count_groups(r["mask"])
    row = {"date": today, "status": "ok", "model": cal["model"],
           "spots": r["count"], "groups": g,
           "area_frac": r["area_px"] / r["disk_area_px"],
           "est_sn": r["count"] + 10 * g,
           "sn_calibrated": cal["w_spots"] * r["count"] + cal["w_groups"] * g + cal["intercept"]}
except Exception as e:
    row = {"date": today, "status": "failed", "error": str(e)}     # a failed day is logged, not hidden

# 2. official estimates (EISN)
try:
    text = requests.get("https://sidc.be/SILSO/DATA/EISN/EISN_current.csv", timeout=60).text
    saved = 0
    for line in text.strip().split("\n"):
        p = [x.strip() for x in line.split(",") if x.strip() != ""]
        if len(p) < 7:
            continue
        d = f"{int(p[0])}-{int(p[1]):02d}-{int(p[2]):02d}"
        db.eisn.update_one({"date": d},
                           {"$set": {"date": d, "eisn": float(p[4]),
                                     "eisn_std": float(p[5]), "stations": int(p[6])}},
                           upsert=True)
        saved += 1
    print("EISN days saved:", saved)
except Exception as e:
    print("EISN not read:", e)

# 3. flares: keep them all (history grows every day) and count the strong ones in the 24 h before the image
mx_prev24, flares_ok = 0, False
try:
    fl = requests.get("https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json",
                      timeout=60).json()
    print("flares found:", len(fl))
    for f in fl:
        db.flares.update_one({"begin_time": f["begin_time"]}, {"$set": f}, upsert=True)
        if str(f.get("max_class", ""))[:1] in ("M", "X"):
            t = pd.to_datetime(f["begin_time"], utc=True)
            if t_img - pd.Timedelta(hours=24) <= t < t_img:
                mx_prev24 += 1
    flares_ok = True
except Exception as e:
    print("flares not read:", e)

# 4. risk level (needs the image result and the flare count)
if row.get("status") == "ok" and flares_ok:
    prev = db.daily.find_one({"date": (now.date() - dt.timedelta(days=2)).isoformat(), "status": "ok"})
    area_change = row["area_frac"] - prev["area_frac"] if prev and "area_frac" in prev else 0.0
    x = {"area_frac": row["area_frac"], "groups": row["groups"], "spots": row["spots"],
         "area_change": area_change, "mx_prev24": mx_prev24}
    z = rm["intercept"] + sum(c * (x[k] - mu) / sd
                              for k, c, mu, sd in zip(rm["features"], rm["coef"], rm["mean"], rm["scale"]))
    p_flare = float(1 / (1 + np.exp(-z)))
    level = "high" if p_flare >= rm["t_high"] else "medium" if p_flare >= rm["t_med"] else "low"
    row.update({"mx_prev24": mx_prev24, "area_change": area_change,
                "risk_score": p_flare, "risk": level, "risk_model": rm["version"]})

# 5. save one row for today
db.daily.update_one({"date": today}, {"$set": row}, upsert=True)
print(row)