import datetime as dt, pathlib, time, requests

API = "https://api.helioviewer.org/v1/takeScreenshot/"
OUT = pathlib.Path("data/images")
OUT.mkdir(parents=True, exist_ok=True)

def fetch(day, when=None):
    path = OUT / f"{day}.png"
    if path.exists():
        return path
    params = {
        "date": when or f"{day}T12:00:00Z",
        "imageScale": 2.4204409,                    # arcsec per pixel
        "layers": "[SDO,HMI,HMI,continuum,1,100]",  # HMI continuum, source ID 18
        "events": "",
        "eventLabels": "false",
        "x0": 0, "y0": 0, "width": 1024, "height": 1024,
        "display": "true", "watermark": "false",
    }
    for attempt in range(3):
        try:
            r = requests.get(API, params=params, timeout=120)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                path.write_bytes(r.content)
                return path
            print("server said:", r.status_code, r.text[:200])
        except requests.RequestException as e:
            print("error:", e)
        time.sleep(5 * (attempt + 1))
    print("failed:", day)
    return None

def fetch_now():
    now = dt.datetime.utcnow()
    return fetch(now.date().isoformat(), when=now.strftime("%Y-%m-%dT%H:%M:%SZ"))

if __name__ == "__main__":
    day = dt.date(2024, 1, 1)
    end = dt.date.today() - dt.timedelta(days=1)
    while day <= end:
        fetch(day.isoformat())
        print("done", day)
        time.sleep(1)
        day += dt.timedelta(days=2)      # every second day-------------------------------------