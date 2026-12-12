import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

m = pd.read_csv("data/compare.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
fl = pd.read_csv("data/flares_hek.csv", parse_dates=["start"])
fl["day"] = fl["start"].dt.date
mx = fl[fl["goes_class"].str[0].isin(["M", "X"])]
mx_count = mx.groupby("day").size()
all_count = fl.groupby("day").size()
mx_days = set(mx_count.index)

m["day"] = m["date"].dt.date
m["mx_today"] = m["day"].map(mx_count).fillna(0)
m["flares_today"] = m["day"].map(all_count).fillna(0)
m["area_change"] = m["area_frac"].diff().fillna(0)
m["next_flare"] = [(d + pd.Timedelta(days=1)) in mx_days for d in m["day"]]

train = m[m["date"] < "2025-07-01"]
val = m[(m["date"] >= "2025-07-01") & (m["date"] < "2026-01-01")]
test = m[m["date"] >= "2026-01-01"]
print("train/val/test days:", len(train), len(val), len(test),
      "  flare days in test:", int(test["next_flare"].sum()))

def tss(pred, truth):
    tp = (pred & truth).sum(); fn = (~pred & truth).sum()
    fp = (pred & ~truth).sum(); tn = (~pred & ~truth).sum()
    r = tp / max(tp + fn, 1); f = fp / max(fp + tn, 1)
    return r, f, r - f

def run(name, cols):
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(train[cols], train["next_flare"])
    pv = model.predict_proba(val[cols])[:, 1]
    vt = val["next_flare"].to_numpy()
    best = max(np.linspace(0.1, 0.9, 33), key=lambda t: tss(pv >= t, vt)[2])   # cut-off chosen on val only
    pt = model.predict_proba(test[cols])[:, 1]
    tt = test["next_flare"].to_numpy()
    r, f, t = tss(pt >= best, tt)
    print(f"{name:32s} AUC: {roc_auc_score(tt, pt):.3f}  caught: {r:.2f}  false alarms: {f:.2f}  skill (TSS): {t:+.2f}")

tt = test["next_flare"].to_numpy()
r, f, t = tss((test["mx_today"] > 0).to_numpy(), tt)
print(f"{'same as today (baseline)':32s} AUC:   n/a  caught: {r:.2f}  false alarms: {f:.2f}  skill (TSS): {t:+.2f}")

run("sunspots only", ["area_frac", "groups", "spots", "area_change"])
run("flare history only", ["mx_today", "flares_today"])
run("sunspots + flare history", ["area_frac", "groups", "spots", "area_change", "mx_today", "flares_today"])