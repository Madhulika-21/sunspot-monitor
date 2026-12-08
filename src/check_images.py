import pathlib, random, cv2, numpy as np

files = sorted(pathlib.Path("data/images").glob("*.png"))
print("total:", len(files))

bad = []
for f in files:
    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != (1024, 1024) or img.mean() < 20:
        bad.append(f.name)
print("suspicious images:", bad)

# a picture of 12 random images, to look at
sample = random.sample(files, 12)
tiles = [cv2.resize(cv2.imread(str(f)), (256, 256)) for f in sample]
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]
cv2.imwrite("data/sample_sheet.png", np.vstack(rows))
print([f.name for f in sample])