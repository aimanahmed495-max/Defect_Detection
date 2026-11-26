"""Check AITEX masks: size match, per-image defect area, connected components, and red overlays.
Usage: python3 src/inspect_masks.py [--root archive] [--out results]
"""
import argparse, csv, glob, os, re
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="archive")
ap.add_argument("--out", default="results")
a = ap.parse_args()

NAMES = {2:"broken_end",6:"broken_yarn",10:"broken_pick",16:"weft_curling",19:"fuzzy_ball",
         22:"cut_selvage",23:"crease",25:"warp_ball",27:"knots",29:"contamination",30:"nep",36:"weft_crack"}
ov_dir = os.path.join(a.out, "overlays"); os.makedirs(ov_dir, exist_ok=True)
rows, problems = [], []
for p in sorted(glob.glob(os.path.join(a.root, "Defect_images", "*.png"))):
    stem = os.path.basename(p)[:-4]
    m = re.match(r"(\d+)_(\d+)_(\d+)$", stem)
    code, fab = int(m[2]), int(m[3])
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    masks = sorted(glob.glob(os.path.join(a.root, "Mask_images", stem + "_mask*.png")))
    if not masks:
        problems.append((stem, "no mask")); continue
    mk = np.zeros(img.shape, np.uint8)
    for mp in masks:
        mm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if mm.shape != img.shape: problems.append((stem, f"mask shape {mm.shape} != {img.shape}")); continue
        mk |= (mm > 127).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
    boxes = [tuple(int(v) for v in st[i, :4]) for i in range(1, n) if st[i, 4] >= 20]
    rows.append(dict(image=stem, code=code, name=NAMES.get(code, "?"), fabric=fab, n_masks=len(masks),
                     area_px=int(mk.sum()), n_components=len(boxes), boxes=boxes))
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR); ov = rgb.copy(); ov[mk > 0] = (0, 0, 255)
    out = cv2.addWeighted(rgb, 0.5, ov, 0.5, 0)
    for x, y, w, h in boxes: cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
    d = os.path.join(ov_dir, f"{code:03d}_{NAMES.get(code,'?')}"); os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, stem + ".png"), out)
with open(os.path.join(a.out, "mask_stats.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "defective images processed;", len(problems), "problems", problems)
by = {}
for r in rows: by.setdefault((r["code"], r["name"]), []).append(r)
print("code name  imgs  median_area  median_components  median_box_w x h")
for (c, nme), rs in sorted(by.items(), key=lambda x: -len(x[1])):
    bx = [b for r in rs for b in r["boxes"]]
    print(f"{c:03d} {nme:14s} {len(rs):3d}  {int(np.median([r['area_px'] for r in rs])):7d}  "
          f"{np.median([r['n_components'] for r in rs]):.0f}  "
          f"{int(np.median([b[2] for b in bx])) if bx else 0} x {int(np.median([b[3] for b in bx])) if bx else 0}")
