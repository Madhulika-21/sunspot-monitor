import cv2, numpy as np
from threshold import find_spots

dates = ["2024-05-10", "2024-12-24", "2025-04-17", "2025-06-18", "2025-10-06", "2026-02-01"]
tiles = []
for d in dates:
    path = f"data/images/{d}.png"
    r = find_spots(path)
    img = cv2.imread(path)
    for (x, y, w, h) in r["boxes"]:
        cv2.rectangle(img, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 0, 255), 1)
    print(d, "spots:", r["count"], "area_px:", r["area_px"])
    tiles.append(cv2.resize(img, (512, 512)))

rows = [np.hstack(tiles[0:3]), np.hstack(tiles[3:6])]
cv2.imwrite("data/threshold_check.png", np.vstack(rows))