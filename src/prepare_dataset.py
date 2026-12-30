"""Convert selected TACO categories to four YOLO material classes."""
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset" / "TACO-master" / "TACO" / "data"
DEST = ROOT / "dataset" / "yolo_materials"
NAMES = ["paper", "cardboard", "plastic", "metal"]

# Conservative mapping by TACO category name. Composite/uncertain items are excluded.
GROUPS = {
    "paper": ["Magazine paper", "Wrapping paper", "Normal paper", "Paper bag"],
    "cardboard": ["Toilet tube", "Egg carton", "Corrugated carton"],
    "plastic": ["Other plastic bottle", "Clear plastic bottle", "Plastic bottle cap",
                "Disposable plastic cup", "Other plastic cup", "Plastic lid",
                "Other plastic", "Plastic film", "Garbage bag", "Other plastic wrapper",
                "Single-use carrier bag", "Polypropylene bag", "Spread tub",
                "Tupperware", "Disposable food container", "Other plastic container",
                "Plastic utensils", "Plastic straw"],
    "metal": ["Aluminium foil", "Metal bottle cap", "Food Can", "Drink can",
              "Metal lid", "Pop tab", "Scrap metal"],
}

def main():
    if DEST.exists():
        raise SystemExit(f"Output already exists: {DEST}. Move it before rerunning.")
    data = json.loads((SOURCE / "annotations.json").read_text(encoding="utf-8"))
    lookup = {name: idx for idx, group in enumerate(NAMES) for name in GROUPS[group]}
    categories = {c["id"]: lookup[c["name"]] for c in data["categories"] if c["name"] in lookup}
    images = {im["id"]: im for im in data["images"]}
    labels = {}
    for ann in data["annotations"]:
        if ann["category_id"] not in categories or ann.get("iscrowd", 0):
            continue
        im = images[ann["image_id"]]
        w, h = im["width"], im["height"]
        x, y, bw, bh = ann["bbox"]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
            continue
        values = ((x1 + x2) / (2*w), (y1 + y2) / (2*h), (x2-x1)/w, (y2-y1)/h)
        line = str(categories[ann["category_id"]]) + " " + " ".join(f"{v:.6f}" for v in values)
        labels.setdefault(im["id"], []).append(line)

    ids = sorted(i for i in labels if (SOURCE / images[i]["file_name"]).is_file())
    if len(ids) < 10:
        raise SystemExit("Too few matching images. Check the TACO data path.")
    random.Random(42).shuffle(ids)
    a, b = int(len(ids)*0.70), int(len(ids)*0.85)
    splits = {"train": ids[:a], "val": ids[a:b], "test": ids[b:]}
    DEST.mkdir(parents=True)
    for split, image_ids in splits.items():
        image_dir, label_dir = DEST / "images" / split, DEST / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for i in image_ids:
            src = SOURCE / images[i]["file_name"]
            shutil.copy2(src, image_dir / f"{i}{src.suffix.lower()}")
            (label_dir / f"{i}.txt").write_text("\n".join(labels[i]) + "\n", encoding="utf-8")
        print(f"{split}: {len(image_ids)} images")
    config = "path: " + json.dumps(DEST.as_posix()) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    config += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    (DEST / "data.yaml").write_text(config, encoding="utf-8")
    print(f"Ready: {DEST / 'data.yaml'}")

if __name__ == "__main__":
    main()
