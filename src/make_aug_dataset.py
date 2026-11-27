"""Rare-class OVERSAMPLING via defect-centered crops (TRAINING ONLY): like make_crop_dataset.py, but the number of crops per defect
depends on the class (rare classes get many more). Usage: python3 src/make_aug_dataset.py -> data/yolo/kfold3aug_fold{0,1,2}/
(Original description: Defect-centered crop augmentation (TRAINING ONLY). For each fold, adds extra crops around every labeled defect in the
fold's TRAIN images (3 jittered crops per defect; 256 px wide, or 512 px wide for long defects such as broken_pick).
val/test tiles are the original ones, so scores stay comparable with the plain tiling runs.
Usage: python3 src/make_crop_dataset.py   -> data/yolo/kfold3aug_fold{0,1,2}/ (data.yaml points at the original val/test)
"""
import glob, json, os, random, re
import cv2, numpy as np
CLASSES = [19, 30, 10, 22, 2]; NAMES = {19: "fuzzy_ball", 30: "nep", 10: "broken_pick", 22: "cut_selvage", 2: "broken_end"}
CIDX = {c: i for i, c in enumerate(CLASSES)}
H, PAD, MIN_AREA = 256, 2, 10
KC = {19: 2, 30: 5, 10: 8, 22: 10, 2: 10}  # crops per labeled defect by class code (rare classes oversampled)
rng = random.Random(0)

def boxes_for(rel):
    stem = os.path.basename(rel)[:-4]; code = int(re.match(r"(\d+)_(\d+)_(\d+)", stem)[2]); mk = None
    for mp in glob.glob(f"archive/Mask_images/{stem}_mask*.png"):
        m = cv2.imread(mp, 0) > 127; mk = m if mk is None else (mk | m)
    n, _, st, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8); W = mk.shape[1]; out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= MIN_AREA: out.append((max(0, x - PAD), max(0, y - PAD), min(W, x + w + PAD), min(H, y + h + PAD)))
    return code, out

def label_crop(boxes, x0, CW, code):
    lab = []
    for bx0, by0, bx1, by1 in boxes:
        ix0, ix1 = max(bx0, x0), min(bx1, x0 + CW)
        if ix1 <= ix0: continue
        frac = (ix1 - ix0) / (bx1 - bx0)
        if frac >= 0.4 or ((bx1 - bx0) > CW and (ix1 - ix0) >= 0.5 * CW):
            lab.append((CIDX[code], ((ix0 + ix1) / 2 - x0) / CW, (by0 + by1) / 2 / H, (ix1 - ix0) / CW, (by1 - by0) / H))
        else: return None  # ambiguous partial box -> skip this crop
    return lab

for fo in json.load(open("splits/kfold3.json")):
    name = f"kfold3aug_fold{fo['fold']}"; base = f"kfold3_fold{fo['fold']}"; out = f"data/yolo/{name}"
    os.makedirs(f"{out}/images/train_crops", exist_ok=True); os.makedirs(f"{out}/labels/train_crops", exist_ok=True)
    n = 0; per = {}
    for rel in fo["train"]:
        stem0 = os.path.basename(rel)[:-4]
        if int(re.match(r"(\d+)_(\d+)_(\d+)", stem0)[2]) == 0: continue
        code, bs = boxes_for(rel); img = cv2.imread(f"archive/{rel}", 0); W = img.shape[1]
        for bi, (bx0, by0, bx1, by1) in enumerate(bs):
            CW = 512 if (bx1 - bx0) > 256 else 256
            for k in range(KC[code]):
                lo, hi = max(0, bx0 - CW // 4), min(W - CW, bx1 - CW // 2)
                if hi < lo: lo = hi = min(max(0, (bx0 + bx1) // 2 - CW // 2), W - CW)
                x0 = rng.randint(int(lo), int(hi)); lab = label_crop(bs, x0, CW, code)
                if not lab: continue
                stem = f"{stem0}__b{bi}k{k}_x{x0}"
                cv2.imwrite(f"{out}/images/train_crops/{stem}.png", img[:, x0:x0 + CW])
                with open(f"{out}/labels/train_crops/{stem}.txt", "w") as f:
                    for c, cx, cy, w, h in lab: f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                n += 1; per[NAMES[code]] = per.get(NAMES[code], 0) + 1
    with open(f"{out}/data.yaml", "w") as f:
        f.write(f"train:\n  - ../{base}/images/train\n  - images/train_crops\nval: ../{base}/images/val\ntest: ../{base}/images/test\nnames:\n")
        for i, c in enumerate(CLASSES): f.write(f"  {i}: {NAMES[c]}\n")
    print(name, "extra crops:", n, per)
