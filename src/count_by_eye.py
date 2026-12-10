import pathlib, cv2

IMG = pathlib.Path("data/test_set/images")
OUT = pathlib.Path("data/test_set/human_counts.csv")

done = {}
if OUT.exists():
    for line in OUT.read_text().split("\n")[1:]:
        if line.strip():
            d, n = line.split(",")
            done[d] = n
files = [f for f in sorted(IMG.glob("*.png")) if f.stem not in done]

def save():
    rows = ["date,human_groups"] + [f"{d},{n}" for d, n in sorted(done.items())]
    OUT.write_text("\n".join(rows))

font = cv2.FONT_HERSHEY_SIMPLEX
cv2.namedWindow("count")
i, typed = 0, ""
while i < len(files):
    f = files[i]
    img = cv2.resize(cv2.imread(str(f)), None, fx=0.85, fy=0.85)
    cv2.putText(img, f"{f.stem}   {i + 1}/{len(files)}", (10, 24), font, 0.6, (0, 255, 255), 1)
    cv2.putText(img, "type the number of dark clusters, Enter = save, Backspace = fix, q = quit",
                (10, 48), font, 0.5, (0, 255, 255), 1)
    cv2.putText(img, "count: " + typed, (10, 80), font, 0.9, (0, 255, 0), 2)
    cv2.imshow("count", img)
    k = cv2.waitKey(30) & 0xFF
    if ord("0") <= k <= ord("9"):
        typed += chr(k)
    elif k == 8:
        typed = typed[:-1]
    elif k in (13, 10) and typed != "":
        done[f.stem] = typed
        save()
        typed = ""
        i += 1
    elif k == ord("q"):
        break

cv2.destroyAllWindows()
save()
print("counted so far:", len(done))