"""Prepare the supplied distance dataset and review bounding boxes for YOLO."""
import json
import zipfile
from pathlib import Path, PurePosixPath
import cv2

ROOT = Path(__file__).resolve().parents[1]
ZIP = Path.home() / "Downloads" / "recycle_dataset_distance.zip"
RAW = ROOT / "dataset" / "distance_raw"
OUT = ROOT / "dataset" / "distance_yolo"
NAMES = ["paper", "cardboard", "plastic", "metal"]
SPLITS = ["train", "val", "test"]


def unpack():
    if RAW.exists():
        return
    with zipfile.ZipFile(ZIP) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir():
                continue
            if len(parts) == 2 and parts[1] == "LICENSE_TrashNet.txt":
                target = RAW / parts[1]
            elif (len(parts) == 4 and parts[0] == "recycle_distance"
                  and parts[1] in SPLITS and parts[2] in NAMES
                  and Path(parts[3]).suffix.lower() == ".jpg"
                  and "\\" not in parts[3] and parts[3] not in (".", "..")):
                target = RAW.joinpath(*parts[1:])
            else:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(entry))


def main():
    unpack()
    if not RAW.exists():
        raise SystemExit("Dataset extraction failed.")
    OUT.mkdir(parents=True, exist_ok=True)
    license_file = RAW / "LICENSE_TrashNet.txt"
    if license_file.exists():
        (OUT / "LICENSE_TrashNet.txt").write_bytes(license_file.read_bytes())
    config = "path: " + json.dumps(OUT.as_posix()) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    config += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    (OUT / "data.yaml").write_text(config, encoding="utf-8")
    for split in SPLITS:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    files = [(split, cls, p) for split in SPLITS for cls in NAMES
             for p in sorted((RAW / split / cls).glob("*.jpg"))]
    if not files:
        raise SystemExit("No images found in distance_raw.")
    skipped_path = OUT / "skipped.json"
    skipped = set(json.loads(skipped_path.read_text(encoding="utf-8"))) if skipped_path.exists() else set()
    window = "RecySort label review"
    cv2.namedWindow(window)
    boxes, drag = [], []
    current_class = 0
    dw = dh = 1

    def mouse(event, x, y, flags, param):
        x, y = min(max(x, 0), dw - 1), min(max(y, 0), dh - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            drag[:] = [(x, y)]
        elif event == cv2.EVENT_MOUSEMOVE and drag:
            drag[1:] = [(x, y)]
        elif event == cv2.EVENT_LBUTTONUP and drag:
            x0, y0 = drag[0]
            l, r = sorted((x0, x))
            t, b = sorted((y0, y))
            if r - l >= 4 and b - t >= 4:
                boxes.append((current_class, l, t, r, b))
            drag.clear()

    cv2.setMouseCallback(window, mouse)
    try:
        for index, (split, cls, path) in enumerate(files, 1):
            stem = f"{cls}_{path.stem}"
            label = OUT / "labels" / split / (stem + ".txt")
            dest = OUT / "images" / split / (stem + ".jpg")
            key = f"{split}/{cls}/{path.name}"
            if label.exists() and dest.exists() or key in skipped:
                continue
            image = cv2.imread(str(path))
            if image is None:
                print(f"Unreadable: {path}")
                continue
            h, w = image.shape[:2]
            scale = min(1, 960 / w, 640 / h)
            dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
            base = cv2.resize(image, (dw, dh))
            boxes.clear()
            drag.clear()
            current_class = NAMES.index(cls)
            print(f"{index}/{len(files)}  {key}")
            while True:
                view = base.copy()
                for c, l, t, r, b in boxes:
                    cv2.rectangle(view, (l, t), (r, b), (0, 240, 90), 2)
                    cv2.putText(view, NAMES[c], (l, max(t - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 90), 1)
                if len(drag) == 2:
                    cv2.rectangle(view, drag[0], drag[1], (0, 220, 255), 2)
                cv2.rectangle(view, (0, 0), (dw, 48), (30, 30, 30), -1)
                cv2.putText(view, "Drag box | S save/next | Z undo | N skip | Q quit",
                            (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
                cv2.putText(view, f"{index}/{len(files)}  Class: {NAMES[current_class]} | 1 paper 2 cardboard 3 plastic 4 metal",
                            (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.imshow(window, view)
                k = cv2.waitKey(20) & 0xFF
                if k == ord("q"):
                    return
                if k in (49, 50, 51, 52):
                    current_class = k - 49
                elif k == ord("z") and boxes:
                    boxes.pop()
                elif k == ord("n"):
                    skipped.add(key)
                    skipped_path.write_text(json.dumps(sorted(skipped), indent=2), encoding="utf-8")
                    break
                elif k == ord("s") and boxes:
                    lines = []
                    for c, l, t, r, b in boxes:
                        vals = ((l+r)/(2*dw), (t+b)/(2*dh), (r-l)/dw, (b-t)/dh)
                        lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in vals))
                    dest.write_bytes(path.read_bytes())
                    label.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
