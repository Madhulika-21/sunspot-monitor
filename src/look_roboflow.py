import pathlib, random, cv2, numpy as np

root = pathlib.Path("data/labels/roboflow/train")
files = sorted((root / "images").glob("*.*"))
sample = random.sample(files, 12)
tiles = []
for f in sample:
    img = cv2.imread(str(f))
    h, w = img.shape[:2]
    lab = root / "labels" / (f.stem + ".txt")
    if lab.exists():
        for line in lab.read_text().split("\n"):
            v = line.split()
            if len(v) == 5:                                  # a box
                _, cx, cy, bw, bh = map(float, v)
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            elif len(v) > 5:                                 # an outline
                pts = np.array(v[1:], dtype=float).reshape(-1, 2) * [w, h]
                cv2.polylines(img, [pts.astype(np.int32)], True, (0, 0, 255), 2)
    print(f.name, w, "x", h)
    tiles.append(cv2.resize(img, (400, 400)))

rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]
cv2.imwrite("data/roboflow_check.png", np.vstack(rows))