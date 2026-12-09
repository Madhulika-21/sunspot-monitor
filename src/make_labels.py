import pathlib, cv2
from threshold import find_spots

IMG = pathlib.Path("data/images")
MASKS = pathlib.Path("data/labels/masks")
YOLO = pathlib.Path("data/labels/yolo")
MASKS.mkdir(parents=True, exist_ok=True)
YOLO.mkdir(parents=True, exist_ok=True)

rows = ["date,spots,area_px"]
for p in sorted(IMG.glob("*.png")):
    r = find_spots(p)
    cv2.imwrite(str(MASKS / p.name), r["mask"])           # label for a U-Net
    lines = [f"0 {(x + w / 2) / 1024:.6f} {(y + h / 2) / 1024:.6f} {w / 1024:.6f} {h / 1024:.6f}"
             for x, y, w, h in r["boxes"]]                  # labels for YOLO
    (YOLO / f"{p.stem}.txt").write_text("\n".join(lines))
    rows.append(f"{p.stem},{r['count']},{r['area_px']}")

pathlib.Path("data/labels/auto_counts.csv").write_text("\n".join(rows))
print("labelled images:", len(rows) - 1)