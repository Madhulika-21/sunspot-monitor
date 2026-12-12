import json, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

m = pd.read_csv("data/compare.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
fl = pd.read_csv("data/flares_hek.csv", parse_dates=["start"])
mx = fl[fl["goes_class"].str[0].isin(["M", "X"])]["start"].sort_values().to_numpy()

def count_between(a, b):
    return int(np.searchsorted(mx, b.to_datetime64()) - np.searchsorted(mx, a.to_datetime64()))

H24 = pd.Timedelta(hours=24)
t0 = m["date"] + pd.Timedelta(hours=12)                 # the images are taken at 12:00 UTC
m["mx_prev24"] = [count_between(t - H24, t) for t in t0]
m["next_flare"] = [count_between(t, t + H24) > 0 for t in t0]
gap = m["date"].diff().dt.days
m["area_change"] = np.where(gap == 2, m["area_frac"].diff(), 0.0)    # change since 2 days earlier

FEATS = ["area_frac", "groups", "spots", "area_change", "mx_prev24"]
train = m[m["date"] < "2025-07-01"]
val = m[(m["date"] >= "2025-07-01") & (m["date"] < "2026-01-01")]
test = m[m["date"] >= "2026-01-01"].copy()

sc = StandardScaler().fit(train[FEATS])
lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(train[FEATS]), train["next_flare"])
score = lambda df: lr.predict_proba(sc.transform(df[FEATS]))[:, 1]

def tss(pred, truth):
    tp = (pred & truth).sum(); fn = (~pred & truth).sum()
    fp = (pred & ~truth).sum(); tn = (~pred & ~truth).sum()
    r = tp / max(tp + fn, 1); f = fp / max(fp + tn, 1)
    return r, f, r - f

sv = score(val); vt = val["next_flare"].to_numpy()
t_med = max(np.linspace(0.1, 0.9, 33), key=lambda t: tss(sv >= t, vt)[2])   # chosen on late 2025 only
t_high = max(float(np.quantile(sv, 0.80)), t_med + 0.10)

test["score"] = score(test)
test["level"] = np.where(test["score"] >= t_high, "high", np.where(test["score"] >= t_med, "medium", "low"))
tt = test["next_flare"].to_numpy()
r, f, t = tss((test["level"] != "low").to_numpy(), tt)
print(f"2026 test: medium-or-high caught {r:.2f}, false alarms {f:.2f}, skill (TSS) {t:+.2f}")
r2, f2, t2 = tss((test["mx_prev24"] > 0).to_numpy(), tt)
print(f"baseline (strong flare in the previous 24 h): caught {r2:.2f}, false alarms {f2:.2f}, skill (TSS) {t2:+.2f}")
print("overall share of 2026 days followed by a strong flare:", round(tt.mean() * 100), "%")
for lv in ["low", "medium", "high"]:
    sub = test[test["level"] == lv]
    share = f"{sub['next_flare'].mean() * 100:.0f}" if len(sub) else "n/a"
    print(f"{lv:7s} {len(sub):4d} days   followed by a strong flare: {share} %")

cal = {"version": "risk-v2", "features": FEATS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
       "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
       "t_med": float(t_med), "t_high": float(t_high), "image_hour_utc": 12}
pathlib.Path("models/risk_model.json").write_text(json.dumps(cal, indent=2))
print("saved models/risk_model.json")