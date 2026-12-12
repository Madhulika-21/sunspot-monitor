import cv2
import pathlib, shutil, zipfile

IMG = pathlib.Path("data/images")
LAB = pathlib.Path("data/labels/yolo")
OUT = pathlib.Path("data/yolo_dataset")

def split(stem):
    if stem < "2025-07-01":
        return "train"            # 2024 to mid 2025
    if stem < "2026-01-01":
        return "val"              # late 2025
    return "test"                 # 2026, the exam

if OUT.exists():
    shutil.rmtree(OUT)

counts = {"train": 0, "val": 0, "test": 0}
for p in sorted(IMG.glob("*.png")):
    lab = LAB / f"{p.stem}.txt"
    if not lab.exists():
        print("skipped (no label file):", p.name)
        continue
    s = split(p.stem)
    (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(p))
    cv2.imwrite(str(OUT / "images" / s / (p.stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.copy(lab, OUT / "labels" / s / lab.name)
    counts[s] += 1

(OUT / "data.yaml").write_text(
    "path: /content/sunspot\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: sunspot\n")
print(counts)

with zipfile.ZipFile("data/sunspot_dataset.zip", "w", zipfile.ZIP_STORED) as z:
    for f in OUT.rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to(OUT))
print("zip size MB:", round(pathlib.Path("data/sunspot_dataset.zip").stat().st_size / 1e6))