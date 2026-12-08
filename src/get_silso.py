import io
import requests
import pandas as pd

URL = "https://sidc.be/SILSO/DATA/SN_d_tot_V2.0.txt"
cols = ["year", "month", "day", "frac_year", "sn", "sn_std", "n_obs", "flag"]

r = requests.get(URL, timeout=60)
r.raise_for_status()

df = pd.read_csv(io.StringIO(r.text), sep=r"\s+", header=None, names=cols)
df["date"] = pd.to_datetime(df[["year", "month", "day"]])
df = df[df["sn"] >= 0]            # -1 means missing
df[["date", "sn", "sn_std", "n_obs"]].to_csv("data/silso/daily_sn.csv", index=False)
print(df.tail())
print("rows saved:", len(df))