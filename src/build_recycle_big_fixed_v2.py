"""Build a conservative, provisional revision of the supplied recycling ZIP."""
import csv, json, random, shutil, zipfile
from pathlib import Path, PurePosixPath
import cv2
import numpy as np

ROOT = Path.home() / "Documents/RecySort_AI"
ZIP = Path.home() / "Downloads/recycle_big_dataset.zip"
OUT = ROOT / "dataset/recycle_big_fixed_v2"
NAMES = ["paper", "cardboard", "plastic", "metal"]
RNG = random.Random(42)


def read_image(z, name):
    return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)


def phash(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    d = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].ravel()
    return sum(int(v) << i for i, v in enumerate(d > np.median(d[1:])))


def refine(im, original):
    h, w = im.shape[:2]
    small = cv2.resize(im, (400, round(h * 400 / w)))
    sh, sw = small.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    bg = np.zeros((1, 65), np.float64)
    fg = bg.copy()
    cv2.setRNGSeed(42)
    cv2.grabCut(small, mask, (max(1,int(sw*.02)), max(1,int(sh*.02)),
                int(sw*.96), int(sh*.96)), bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    binary = np.uint8((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return None
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, bw, bh, area = stats[idx]
    if area / (sw*sh) < .015:
        return None
    green = (x/sw, y/sh, (x+bw)/sw, (y+bh)/sh)
    cx, cy, ow, oh = original
    old = (max(0,cx-ow/2), max(0,cy-oh/2), min(1,cx+ow/2), min(1,cy+oh/2))
    inter = max(0,min(green[2],old[2])-max(green[0],old[0])) * max(0,min(green[3],old[3])-max(green[1],old[1]))
    ga = (green[2]-green[0])*(green[3]-green[1])
    oa = (old[2]-old[0])*(old[3]-old[1])
    iou = inter / max(ga+oa-inter, 1e-8)
    if iou < .35:
        return None
    box = (min(green[0],old[0]), min(green[1],old[1]),
           max(green[2],old[2]), max(green[3],old[3]))
    alpha = np.uint8(labels == idx) * 255
    alpha = cv2.resize(alpha, (w,h), interpolation=cv2.INTER_NEAREST)
    alpha = cv2.GaussianBlur(alpha, (3,3), .7)
    return box, alpha, float(iou)


def yolo_box(box):
    l,t,r,b = box
    return ((l+r)/2, (t+b)/2, r-l, b-t)


def line(cls, box):
    return str(cls) + " " + " ".join(f"{v:.6f}" for v in yolo_box(box))


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. Rename it before rebuilding.")
    cv2.setNumThreads(1)
    records, rejected, empties, synth_bg = [], [], [], []
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if "/images/" in n and n.lower().endswith(".jpg")]
        for n in names:
            stem = PurePosixPath(n).stem
            if stem.startswith("single_"):
                label = n.replace("/images/", "/labels/").removesuffix(".jpg") + ".txt"
                values = z.read(label).decode("utf8").split()
                if len(values) != 5:
                    rejected.append((stem, "not a single box")); continue
                cls = int(float(values[0]))
                if cls not in range(4):
                    rejected.append((stem, "unknown class")); continue
                im = read_image(z, n)
                try:
                    result = refine(im, list(map(float,values[1:])))
                except (cv2.error, ValueError, TypeError):
                    result = None
                if result is None:
                    rejected.append((stem, "low segmentation agreement")); continue
                box, alpha, iou = result
                records.append({"name":stem, "cls":cls, "image":im, "box":box,
                                "alpha":alpha, "iou":iou, "hash":phash(im)})
            elif stem.startswith("empty_real_"):
                im = read_image(z,n)
                if im is not None:
                    empties.append({"name":stem,"image":im,"hash":phash(im)})
            elif stem.startswith("empty_synth_"):
                im = read_image(z,n)
                if im is not None:
                    synth_bg.append((stem,im))
    # Group visually close images before assigning splits.
    all_items = records + empties
    parents = list(range(len(all_items)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def join(i,j):
        parents[find(i)] = find(j)
    for i in range(len(all_items)):
        for j in range(i):
            if (all_items[i]["hash"] ^ all_items[j]["hash"]).bit_count() <= 5:
                join(i,j)
    groups = {}
    for i in range(len(all_items)):
        groups.setdefault(find(i), []).append(i)
    group_list = list(groups.values())
    RNG.shuffle(group_list)
    total = len(all_items)
    assigned = {"train":[],"val":[],"test":[]}
    targets = {"train":.70*total,"val":.15*total,"test":.15*total}
    for group in group_list:
        split = max(targets, key=lambda k: targets[k] - len(assigned[k]))
        assigned[split].extend(group)
    OUT.mkdir(parents=True)
    for split in assigned:
        (OUT/"images"/split).mkdir(parents=True)
        (OUT/"labels"/split).mkdir(parents=True)
    manifest = []
    def save(split, stem, image, lines, info):
        dest = OUT/"images"/split/(stem+".jpg")
        if not cv2.imwrite(str(dest), image, [cv2.IMWRITE_JPEG_QUALITY,95]):
            raise RuntimeError(f"Cannot write {dest}")
        (OUT/"labels"/split/(stem+".txt")).write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf8")
        manifest.append({"split":split,"image":stem+".jpg",**info})
    train_cutouts = []
    for split, ids in assigned.items():
        for i in ids:
            rec = all_items[i]
            if i < len(records):
                save(split, rec["name"], rec["image"], [line(rec["cls"],rec["box"])],
                     {"type":"single_auto_refined","segmentation_iou":rec["iou"]})
                if split == "train":
                    ys,xs = np.where(rec["alpha"] > 100)
                    if len(xs):
                        l,r,t,b = xs.min(),xs.max()+1,ys.min(),ys.max()+1
                        cut = np.dstack((rec["image"][t:b,l:r],rec["alpha"][t:b,l:r]))
                        train_cutouts.append((rec["cls"],rec["name"],cut))
            else:
                save(split,rec["name"],rec["image"],[],{"type":"provided_real_negative_unverified"})
    if not train_cutouts or not synth_bg:
        raise RuntimeError("Missing training cutouts or backgrounds.")
    # Original mixed scenes are excluded because their source provenance is unknown.
    # New composites use training sources only.
    for k in range(250):
        bgname,bg = RNG.choice(synth_bg)
        canvas = cv2.resize(bg,(640,640)).copy()
        boxes, used, regions = [], [], []
        for _ in range(RNG.randint(2,4)):
            cls, name, cut = RNG.choice(train_cutouts)
            ch,cw = cut.shape[:2]
            size = RNG.randint(130,260)
            scale = size/max(ch,cw)
            nw,nh = max(8,round(cw*scale)),max(8,round(ch*scale))
            obj = cv2.resize(cut,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
            for attempt in range(40):
                x,y = RNG.randint(0,640-nw),RNG.randint(0,640-nh)
                reg = (x,y,x+nw,y+nh)
                if all(reg[2]+8<q[0] or reg[0]-8>q[2] or reg[3]+8<q[1] or reg[1]-8>q[3] for q in regions):
                    break
            else:
                continue
            alpha = obj[:,:,3:4].astype(np.float32)/255
            area = canvas[y:y+nh,x:x+nw].astype(np.float32)
            canvas[y:y+nh,x:x+nw] = np.uint8(obj[:,:,:3]*alpha + area*(1-alpha))
            yy,xx = np.where(obj[:,:,3] > 100)
            if not len(xx):
                continue
            boxes.append(line(cls,((x+xx.min())/640,(y+yy.min())/640,
                                   (x+xx.max()+1)/640,(y+yy.max()+1)/640)))
            regions.append(reg); used.append(name)
        if len(boxes)>=2:
            save("train",f"composite_train_{k:04}",canvas,boxes,
                 {"type":"synthetic_composite","sources":used,"background":bgname})
    for k,(name,im) in enumerate(synth_bg):
        save("train",f"synthetic_negative_{k:04}",im,[],{"type":"synthetic_negative","source":name})
    cfg = {"path":OUT.as_posix(),"train":"images/train","val":"images/val","test":"images/test",
           "names":{i:n for i,n in enumerate(NAMES)}}
    # JSON is valid YAML.
    (OUT/"data.yaml").write_text(json.dumps(cfg,indent=2),encoding="utf8")
    with (OUT/"manifest.jsonl").open("w",encoding="utf8") as f:
        for r in manifest: f.write(json.dumps(r)+"\n")
    with (OUT/"excluded.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f); writer.writerow(["image","reason"]); writer.writerows(rejected)
    print("Saved",OUT,flush=True)
    for split in assigned:
        print(split, sum(r["split"]==split for r in manifest),flush=True)
    print("Accepted singles",len(records),"excluded singles",len(rejected),
          "real negatives",len(empties),"synthetic backgrounds",len(synth_bg),flush=True)


if __name__ == "__main__":
    main()
