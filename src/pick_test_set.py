import pathlib, shutil

imgs = sorted(p for p in pathlib.Path("data/images").glob("2026-*.png"))
step = len(imgs) / 100
chosen = [imgs[int(i * step)] for i in range(100)]

out_i = pathlib.Path("data/test_set/images")
out_l = pathlib.Path("data/test_set/labels")
out_i.mkdir(parents=True, exist_ok=True)
out_l.mkdir(parents=True, exist_ok=True)

for p in chosen:
    shutil.copy(p, out_i / p.name)
    shutil.copy(f"data/labels/yolo/{p.stem}.txt", out_l / f"{p.stem}.txt")

print("2026 images available:", len(imgs))
print("test set images:", len(chosen))