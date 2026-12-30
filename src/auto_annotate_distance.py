"""Create approximate YOLO boxes for the supplied single-item distance images."""
import csv
import json
import shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "distance_raw"
PREVIOUS = ROOT / "dataset" / "distance_yolo"
OUT = ROOT / "dataset" / "distance_assisted"
NAMES = ["paper", "cardboard", "plastic", "metal"]
SPLITS = ["train", "val", "test"]


def estimate(im):
    h, w = im.shape[:2]
    scale = min(1, 400 / max(h, w))
    small = cv2.resize(im, (round(w * scale), round(h * scale)))
    sh, sw = small.shape[:2]
    if min(sh, sw) < 12:
        return (0, 0, 1, 1), 0
    mask = np.zeros((sh, sw), np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    rect = (max(1, int(sw * .025)), max(1, int(sh * .025)),
            max(2, int(sw * .95)), max(2, int(sh * .95)))
    cv2.setRNGSeed(42)
    cv2.grabCut(small, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    m = np.uint8((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return (0, 0, 1, 1), 0
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, bw, bh, area = stats[idx]
    pad = max(2, round(max(bw, bh) * .015))
    l, t = max(0, x - pad), max(0, y - pad)
    r, b = min(sw, x + bw + pad), min(sh, y + bh + pad)
    return (l / sw, t / sh, r / sw, b / sh), float(area / (sw * sh))


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. Rename it before creating a new version.")
    if not RAW.is_dir():
        raise SystemExit("Extract distance_raw first.")
    cv2.setNumThreads(1)
    OUT.mkdir()
    license_file = RAW / "LICENSE_TrashNet.txt"
    if license_file.exists():
        shutil.copy2(license_file, OUT / license_file.name)
    rows = []
    for split in SPLITS:
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        for cls, name in enumerate(NAMES):
            for path in sorted((RAW / split / name).glob("*.jpg")):
                stem = f"{name}_{path.stem}"
                dest = OUT / "images" / split / (stem + ".jpg")
                label = OUT / "labels" / split / (stem + ".txt")
                prior = PREVIOUS / "labels" / split / (stem + ".txt")
                im = cv2.imread(str(path))
                if im is None:
                    rows.append([split, path.name, "unreadable", "yes"])
                    continue
                if prior.is_file() and prior.read_text(encoding="utf-8").strip():
                    shutil.copy2(prior, label)
                    source, review = "existing", "check"
                else:
                    try:
                        (l, t, r, b), fraction = estimate(im)
                    except cv2.error:
                        (l, t, r, b), fraction = (0, 0, 1, 1), 0
                    width, height = r - l, b - t
                    vals = ((l + r) / 2, (t + b) / 2, width, height)
                    label.write_text(str(cls) + " " + " ".join(f"{v:.6f}" for v in vals) + "\n",
                                     encoding="utf-8")
                    source = "automatic"
                    review = "yes" if fraction == 0 or width * height < .025 or width * height > .90 else "sample"
                shutil.copy2(path, dest)
                rows.append([split, path.name, source, review])
        print(f"Finished {split}: {len(rows)} images processed", flush=True)
    config = "path: " + json.dumps(OUT.as_posix()) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    config += "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(config, encoding="utf-8")
    with (OUT / "review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "original_file", "label_source", "review_priority"])
        writer.writerows(rows)
    print(f"Ready: {OUT}", flush=True)


if __name__ == "__main__":
    main()
