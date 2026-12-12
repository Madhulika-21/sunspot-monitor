import pandas as pd
from sunpy.net import attrs as a, hek

client = hek.HEKClient()
periods = [("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
           ("2025-01-01", "2025-07-01"), ("2025-07-01", "2026-01-01"),
           ("2026-01-01", "2026-07-01"), ("2026-07-01", "2026-12-08")]

parts = []
for start, end in periods:
    try:
        res = client.search(a.Time(start, end), a.hek.EventType("FL"),
                            a.hek.OBS.Observatory == "GOES")
    except Exception as e:
        print(start, "to", end, ": failed:", str(e)[:150])
        continue
    print(start, "to", end, ":", len(res), "records")
    if len(res):
        parts.append(pd.DataFrame({
            "start": [str(x) for x in res["event_starttime"]],
            "goes_class": [str(x) for x in res["fl_goescls"]],
        }))

if parts:
    df = pd.concat(parts)
    df = df[df["goes_class"].str.len() > 1].drop_duplicates()
    df.to_csv("data/flares_hek.csv", index=False)
    print("total flares saved:", len(df))
    print(df.head())
else:
    print("no flare records were downloaded")