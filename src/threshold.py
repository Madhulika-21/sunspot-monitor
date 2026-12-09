import cv2, numpy as np

def find_spots(path, ratio=0.85, min_area=12, edge=0.90):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    # 1. find the solar disk
    _, th = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (cx, cy), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    disk = np.zeros_like(img)
    cv2.circle(disk, (int(cx), int(cy)), int(r * edge), 255, -1)   # skip the very edge
    # 2. flatten brightness (the centre is brighter than the edge)
    f = img.astype(np.float32)
    m = (disk > 0).astype(np.float32)
    bg = cv2.GaussianBlur(f * m, (0, 0), 25) / np.maximum(cv2.GaussianBlur(m, (0, 0), 25), 1e-3)
    flat = f / np.maximum(bg, 1)
    # 3. dark pixels inside the disk are sunspot candidates
    spots = ((flat < ratio) & (disk > 0)).astype(np.uint8) * 255
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(spots)
    keep = [i for i in range(1, n) if stats[i][4] >= min_area]
    boxes = [tuple(int(v) for v in stats[i][:4]) for i in keep]
    mask = np.isin(lab, keep)
    return {"count": len(boxes), "area_px": int(mask.sum()), "boxes": boxes,
            "mask": mask.astype(np.uint8) * 255, "disk_area_px": int((disk > 0).sum())}

def count_groups(mask, gap=25):
    merged = cv2.dilate(mask, np.ones((gap, gap), np.uint8))   # spots within about 25 px join up
    n, _ = cv2.connectedComponents(merged)
    return n - 1