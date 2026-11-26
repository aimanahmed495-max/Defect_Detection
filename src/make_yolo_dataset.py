"""Tile AITEX strips into 256x256 crops (25% overlap) and write YOLO detection datasets.
Usage: python3 src/make_yolo_dataset.py --split kfold3|holdout|lofo [--fabrics 1 2 3] [--qa]
Output: data/yolo/<name>/{images,labels}/{train,val,test} + data.yaml  (data/ is gitignored)
Rules: split by whole image BEFORE tiling (splits/*.json). Boxes come from mask connected components (+2px pad).
A clipped box is kept if >=40% of it is inside the tile, or (for boxes wider than a tile) >=half a tile of it is.
Tiles with a smaller partial overlap are ambiguous and skipped. Train/val keep negatives at --neg-ratio x positives; test keeps all tiles.
"""
import argparse, csv, glob, json, os, random, re, shutil
import cv2, numpy as np

CLASSES = [19, 30, 10, 22, 2]
NAMES = {19: "fuzzy_ball", 30: "nep", 10: "broken_pick", 22: "cut_selvage", 2: "broken_end"}
CIDX = {c: i for i, c in enumerate(CLASSES)}
T, STRIDE, PAD, MIN_AREA, H = 256, 192, 2, 10, 256
ROOT = "archive"

def boxes_for(rel):
    stem = os.path.basename(rel)[:-4]
    code = int(re.match(r"(\d+)_(\d+)_(\d+)", stem)[2])
    if code == 0: return code, []
    mk = None
    for mp in glob.glob(f"{ROOT}/Mask_images/{stem}_mask*.png"):
        m = cv2.imread(mp, 0) > 127
        mk = m if mk is None else (mk | m)
    n, _, st, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
    W = mk.shape[1]; out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < MIN_AREA: continue
        out.append((max(0, x - PAD), max(0, y - PAD), min(W, x + w + PAD), min(H, y + h + PAD)))
    return code, out

def starts(W):
    s = list(range(0, W - T + 1, STRIDE))
    if s[-1] != W - T: s.append(W - T)
    return s

def tile_labels(boxes, x0, code):
    lab, amb = [], False
    for bx0, by0, bx1, by1 in boxes:
        ix0, ix1 = max(bx0, x0), min(bx1, x0 + T)
        if ix1 <= ix0: continue
        frac = (ix1 - ix0) / (bx1 - bx0)
        if frac >= 0.4 or ((bx1 - bx0) > T and (ix1 - ix0) >= 0.5 * T):
            lab.append((CIDX[code], ((ix0 + ix1) / 2 - x0) / T, (by0 + by1) / 2 / H, (ix1 - ix0) / T, (by1 - by0) / H))
        else: amb = True
    return lab, amb

def build(name, split, neg_ratio, qa):
    out = os.path.join("data", "yolo", name)
    # NOTE: files are overwritten in place (deterministic). If you change settings, delete data/yolo/<name> first.
    rng = random.Random(0); manifest = []; qa_n = 0
    for sub in ("train", "val", "test"):
        os.makedirs(f"{out}/images/{sub}", exist_ok=True); os.makedirs(f"{out}/labels/{sub}", exist_ok=True)
        pos, neg = [], []
        for rel in split[sub]:
            img = cv2.imread(f"{ROOT}/{rel}", 0); assert img.shape[0] == H, rel
            code, bs = boxes_for(rel)
            for x0 in starts(img.shape[1]):
                lab, amb = tile_labels(bs, x0, code) if bs else ([], False)
                if amb: continue
                (pos if lab else neg).append((rel, x0, img[:, x0:x0 + T].copy(), lab))
        if sub != "test":
            rng.shuffle(neg); neg = neg[: int(neg_ratio * len(pos))]
        counts = {}
        for rel, x0, tile, lab in pos + neg:
            stem = f"{os.path.basename(rel)[:-4]}__x{x0}"
            cv2.imwrite(f"{out}/images/{sub}/{stem}.png", tile)
            with open(f"{out}/labels/{sub}/{stem}.txt", "w") as f:
                for c, cx, cy, w, h in lab:
                    f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"); counts[c] = counts.get(c, 0) + 1
            manifest.append((sub, stem, rel, x0, len(lab)))
            if qa and sub == "train" and lab and qa_n < 12:
                os.makedirs("results/tile_qa", exist_ok=True)
                v = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
                for c, cx, cy, w, h in lab:
                    p1 = (int((cx - w / 2) * T), int((cy - h / 2) * H)); p2 = (int((cx + w / 2) * T), int((cy + h / 2) * H))
                    cv2.rectangle(v, p1, p2, (0, 255, 0), 1); cv2.putText(v, NAMES[CLASSES[c]], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 255), 1)
                cv2.imwrite(f"results/tile_qa/{name}_{stem}.png", v); qa_n += 1
        print(f"  {name:14s} {sub:5s} tiles {len(pos)+len(neg):5d} (pos {len(pos)}, neg {len(neg)}) boxes/class "
              f"{ {NAMES[CLASSES[c]]: n for c, n in sorted(counts.items())} }")
    with open(f"{out}/data.yaml", "w") as f:
        f.write(f"train: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for i, c in enumerate(CLASSES): f.write(f"  {i}: {NAMES[c]}\n")
    with open(f"{out}/manifest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["subset", "tile", "source_image", "x0", "n_boxes"]); w.writerows(manifest)

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["kfold3", "holdout", "lofo"])
ap.add_argument("--fabrics", type=int, nargs="*", default=[1, 2, 3])
ap.add_argument("--neg-ratio", type=float, default=2.0)
ap.add_argument("--qa", action="store_true")
a = ap.parse_args()
if a.split == "kfold3":
    for fo in json.load(open("splits/kfold3.json")): build(f"kfold3_fold{fo['fold']}", fo, a.neg_ratio, a.qa and fo["fold"] == 0)
elif a.split == "holdout":
    build("holdout", json.load(open("splits/holdout.json")), a.neg_ratio, False)
else:
    for fo in json.load(open("splits/lofo.json")):
        if fo["fabric"] in a.fabrics: build(f"lofo_fabric{fo['fabric']:02d}", fo, a.neg_ratio, False)
