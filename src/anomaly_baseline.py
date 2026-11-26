"""Third model: classical anomaly baseline trained ONLY on defect-free images (no defect labels).
Per fabric: high-pass residual (image - Gaussian blur) -> smooth -> z-score against that fabric's defect-free
training strips -> a tile is flagged if >= MIN_AREA pixels exceed a high quantile of the reference scores.
Evaluated on the same 3-fold test tiles as YOLO (tile-level: defect present or not; class-agnostic).
Usage: python3 src/anomaly_baseline.py
"""
import csv, glob, json, os, re
import cv2, numpy as np

S1, S2, MIN_AREA = 12.0, 1.5, 6
QS = [0.999, 0.9999, 0.99999]
NAMES = {0: "fuzzy_ball", 1: "nep", 2: "broken_pick", 3: "cut_selvage", 4: "broken_end"}

def amap(img):
    f = img.astype(np.float32)
    r = f - cv2.GaussianBlur(f, (0, 0), S1, borderType=cv2.BORDER_REFLECT)
    return cv2.GaussianBlur(np.abs(r), (0, 0), S2, borderType=cv2.BORDER_REFLECT)

fab_of = lambda s: int(re.match(r"\d+_\d+_(\d+)", os.path.basename(s))[1])
rows = []
for fo in json.load(open("splits/kfold3.json")):
    ref = {}
    for rel in fo["train"] + fo["val"]:
        if "/NODefect_images/" in "/" + rel.replace("\\", "/"):
            ref.setdefault(fab_of(rel), []).append(amap(cv2.imread(f"archive/{rel}", 0)).ravel())
    stats = {}
    for fab, arrs in ref.items():
        a = np.concatenate(arrs); mu, sd = float(a.mean()), float(a.std() + 1e-6)
        z = (a - mu) / sd; stats[fab] = (mu, sd, [float(np.quantile(z[::7], q)) for q in QS])
    tdir = f"data/yolo/kfold3_fold{fo['fold']}"
    tiles = sorted(glob.glob(f"{tdir}/images/test/*.png"))
    pred = {q: [] for q in QS}; truth = []; cls = []
    for t in tiles:
        stem = os.path.basename(t)[:-4]; mu, sd, th = stats[fab_of(stem)]
        z = (amap(cv2.imread(t, 0)) - mu) / sd
        for i, q in enumerate(QS): pred[q].append(int((z > th[i]).sum() >= MIN_AREA))
        lab = [l.split()[0] for l in open(f"{tdir}/labels/test/{stem}.txt").read().splitlines() if l.strip()]
        truth.append(int(bool(lab))); cls.append(set(int(c) for c in lab))
    truth = np.array(truth)
    for q in QS:
        p = np.array(pred[q]); tp = int(((p == 1) & (truth == 1)).sum()); fp = int(((p == 1) & (truth == 0)).sum())
        fn = int(((p == 0) & (truth == 1)).sum()); pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        per = {NAMES[c]: round(float(np.mean([p[i] for i in range(len(p)) if c in cls[i]])), 2) for c in NAMES if any(c in s for s in cls)}
        rows.append(dict(fold=fo["fold"], q=q, tp=tp, fp=fp, fn=fn, precision=round(pr, 3), recall=round(rc, 3),
                         f1=round(2 * pr * rc / max(pr + rc, 1e-9), 3), recall_by_class=per))
        print(rows[-1])
os.makedirs("results", exist_ok=True)
with open("results/anomaly_baseline.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
