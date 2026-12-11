import requests

t = requests.get("https://sidc.be/SILSO/DATA/EISN/EISN_current.csv", timeout=60).text
lines = t.strip().split("\n")
print("number of lines:", len(lines))
print("first 3 lines:")
print(*lines[:3], sep="\n")
print("last 3 lines:")
print(*lines[-3:], sep="\n")