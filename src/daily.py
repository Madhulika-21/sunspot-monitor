import os, json, pathlib, datetime as dt
import certifi, requests
from dotenv import load_dotenv
from pymongo import MongoClient
from get_images import fetch_now
from threshold import find_spots, count_groups

load_dotenv()
db = MongoClient(os.environ["MONGODB_URI"], tlsCAFile=certifi.where(),
                 serverSelectionTimeoutMS=20000)["sunspot"]
cal = json.loads(pathlib.Path("models/calibration.json").read_text())
today = dt.datetime.utcnow().date().isoformat()

# 1. today's image, counted by your own detector
try:
    img = fetch_now()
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

# 2. official estimates (EISN): save every recent day, they get more accurate as more stations report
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

# 3. flares of the last 7 days (the file keeps only a week, so we save it every day)
try:
    fl = requests.get("https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json",
                      timeout=60).json()
    print("flares found:", len(fl))
    if fl:
        db.flares.delete_many({})
        db.flares.insert_many(fl)
except Exception as e:
    print("flares not read:", e)

# 4. save one row for today
db.daily.update_one({"date": today}, {"$set": row}, upsert=True)
print(row)