import numpy as np, pandas as pd

m = pd.read_csv("data/compare.csv", parse_dates=["date"]).sort_values("date")
fl = pd.read_csv("data/flares_hek.csv", parse_dates=["start"])
fl = fl[fl["goes_class"].str[0].isin(["M", "X"])]
flare_days = set(fl["start"].dt.date)

# target: a strong flare (M or X) happens on the NEXT day
m["next_flare"] = [(d.date() + pd.Timedelta(days=1)) in flare_days for d in m["date"]]
m["today_flare"] = [d.date() in flare_days for d in m["date"]]
print("days:", len(m), "   days followed by an M/X flare:", int(m["next_flare"].sum()))

train = m[m["date"] < "2025-07-01"]
test = m[m["date"] >= "2026-01-01"].copy()
print("test days (2026):", len(test), "   with a flare next day:", int(test["next_flare"].sum()))

# rule: a day is "medium or high" when it passes cut-offs taken from the training period
p60 = train["area_frac"].quantile(0.6)
g75 = train["groups"].quantile(0.75)
test["alert"] = (test["area_frac"] > p60) | (test["groups"] >= g75)

def scores(pred, truth):
    tp = int((pred & truth).sum()); fn = int((~pred & truth).sum())
    fp = int((pred & ~truth).sum()); tn = int((~pred & ~truth).sum())
    recall = tp / max(tp + fn, 1); false_alarm = fp / max(fp + tn, 1)
    return recall, false_alarm, recall - false_alarm, tp, fn, fp, tn

truth = test["next_flare"].to_numpy()
for name, pred in [("my risk rule", test["alert"].to_numpy()),
                   ("same as today (flare today -> flare tomorrow)", test["today_flare"].to_numpy()),
                   ("always warn", np.ones(len(test), bool)),
                   ("never warn", np.zeros(len(test), bool))]:
    r, f, t, tp, fn, fp, tn = scores(pred, truth)
    print(f"{name:48s} caught: {r:.2f}  false alarms: {f:.2f}  skill (TSS): {t:+.2f}   [TP={tp} FN={fn} FP={fp} TN={tn}]")