"""Export labeled custom photos to YOLO folders, splitting by capture session."""
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "custom_raw"
OUT = ROOT / "dataset" / "custom_yolo"
NAMES = ["paper", "cardboard", "plastic", "metal"]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. Rename it before exporting again.")
    groups = {}
    for image in sorted((RAW / "images").glob("*.jpg")):
        label = RAW / "labels" / (image.stem + ".txt")
        if not label.is_file() or not label.read_text(encoding="utf-8").strip():
            continue
        # Collector names contain date, time, session ID, then image ID.
        session = "_".join(image.stem.split("_")[:3])
        groups.setdefault(session, []).append((image, label))
    sessions = sorted(groups)
    if len(sessions) < 3:
        raise SystemExit("Collect photos in at least 3 separate sessions first.")
    random.Random(42).shuffle(sessions)
    n_train = max(1, min(len(sessions) - 2, int(len(sessions) * 0.7)))
    n_val = max(1, min(len(sessions) - n_train - 1, int(len(sessions) * 0.15)))
    splits = {"train": sessions[:n_train],
              "val": sessions[n_train:n_train + n_val],
              "test": sessions[n_train + n_val:]}
    for split, keys in splits.items():
        images = OUT / "images" / split
        labels = OUT / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        count = 0
        for key in keys:
            for image, label in groups[key]:
                shutil.copy2(image, images / image.name)
                shutil.copy2(label, labels / label.name)
                count += 1
        print(f"{split}: {count} images, {len(keys)} sessions")
    config = "path: " + json.dumps(OUT.as_posix()) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    config += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    (OUT / "data.yaml").write_text(config, encoding="utf-8")
    print(f"Ready: {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
