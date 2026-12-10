import pathlib, cv2

IMG = pathlib.Path("data/test_set/images")
LAB = pathlib.Path("data/test_set/labels")
DONE = pathlib.Path("data/test_set/reviewed.txt")
S = 0.85                                   # display size
files = sorted(IMG.glob("*.png"))
done = set(DONE.read_text().split()) if DONE.exists() else set()
todo = [f for f in files if f.stem not in done]
state = {"boxes": [], "start": None, "cur": None}

def load(stem):
    boxes, p = [], LAB / f"{stem}.txt"
    if p.exists():
        for line in p.read_text().split("\n"):
            if line.strip():
                _, cx, cy, w, h = map(float, line.split())
                boxes.append([(cx - w / 2) * 1024, (cy - h / 2) * 1024, w * 1024, h * 1024])
    return boxes

def save(stem, boxes):
    lines = [f"0 {(x + w / 2) / 1024:.6f} {(y + h / 2) / 1024:.6f} {w / 1024:.6f} {h / 1024:.6f}"
             for x, y, w, h in boxes]
    (LAB / f"{stem}.txt").write_text("\n".join(lines))

def on_mouse(event, mx, my, flags, param):
    px, py = mx / S, my / S
    b = state["boxes"]
    if event == cv2.EVENT_LBUTTONDOWN:                       # delete a box
        hits = [k for k, (x, y, w, h) in enumerate(b)
                if x - 6 <= px <= x + w + 6 and y - 6 <= py <= y + h + 6]
        if hits:
            b.pop(min(hits, key=lambda k: b[k][2] * b[k][3]))
    elif event == cv2.EVENT_RBUTTONDOWN:                     # start a new box
        state["start"] = (px, py)
    elif event == cv2.EVENT_MOUSEMOVE and state["start"]:
        state["cur"] = (px, py)
    elif event == cv2.EVENT_RBUTTONUP and state["start"]:    # finish the new box
        x0, y0 = state["start"]
        x, y, w, h = min(x0, px), min(y0, py), abs(px - x0), abs(py - y0)
        if w > 3 and h > 3:
            b.append([x, y, w, h])
        state["start"] = state["cur"] = None

def render(img, name, i, n):
    view = cv2.resize(img, None, fx=S, fy=S)
    for x, y, w, h in state["boxes"]:
        cv2.rectangle(view, (int(x * S), int(y * S)), (int((x + w) * S), int((y + h) * S)), (0, 0, 255), 1)
    if state["start"] and state["cur"]:
        (x0, y0), (x1, y1) = state["start"], state["cur"]
        cv2.rectangle(view, (int(x0 * S), int(y0 * S)), (int(x1 * S), int(y1 * S)), (0, 255, 0), 1)
    cv2.putText(view, f"{name}   {i + 1}/{n}   boxes: {len(state['boxes'])}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.putText(view, "left-click: delete box | right-drag: add box | n: save+next | b: back | q: quit",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return view

cv2.namedWindow("review")
cv2.setMouseCallback("review", on_mouse)
i = 0
while 0 <= i < len(todo):
    f = todo[i]
    img = cv2.imread(str(f))
    state["boxes"] = load(f.stem)
    while True:
        cv2.imshow("review", render(img, f.stem, i, len(todo)))
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("n"), ord(" ")):
            save(f.stem, state["boxes"])
            with DONE.open("a") as fh:
                fh.write(f.stem + "\n")
            i += 1
            break
        if k == ord("b"):
            save(f.stem, state["boxes"])
            i = max(i - 1, 0)
            break
        if k == ord("q"):
            save(f.stem, state["boxes"])
            i = -1
            break
cv2.destroyAllWindows()
print("paused or finished. reviewed so far:", len(DONE.read_text().split()) if DONE.exists() else 0)