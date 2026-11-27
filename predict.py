"""Run the trained defect detector on a full fabric strip (or any image / folder of images).
Tiles the image into 256x256 pieces (stride 192), runs YOLO on each tile, maps boxes back to full-image
coordinates, merges duplicates across tile overlaps, saves an annotated image and prints per-image timing.

Usage:  python predict.py path/to/strip.png            (or a folder)  [--weights weights/best.pt] [--conf 0.25] [--out predictions]
"""
import argparse, glob, json, os, time
import cv2, numpy as np

T, STRIDE, IMGSZ = 256, 192, 640
COLORS = [(0, 0, 255), (0, 200, 0), (255, 120, 0), (0, 200, 255), (200, 0, 200)]


def starts(n):
    if n <= T: return [0]
    s = list(range(0, n - T + 1, STRIDE))
    if s[-1] != n - T: s.append(n - T)
    return s


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def merge(dets, long_class="broken_pick"):
    """Class-wise NMS (IoU 0.5); then union boxes of long defects that were split across neighbouring tiles."""
    dets = sorted(dets, key=lambda d: -d["conf"]); keep = []
    for d in dets:
        if all(not (k["cls"] == d["cls"] and iou(k["box"], d["box"]) > 0.5) for k in keep): keep.append(d)
    out, used = [], [False] * len(keep)
    for i, d in enumerate(keep):
        if used[i]: continue
        if d["cls"] == long_class:
            for j in range(i + 1, len(keep)):
                e = keep[j]
                if used[j] or e["cls"] != long_class: continue
                x_touch = e["box"][0] <= d["box"][2] + 4 and d["box"][0] <= e["box"][2] + 4
                y_over = min(d["box"][3], e["box"][3]) - max(d["box"][1], e["box"][1]) > 0.5 * min(d["box"][3] - d["box"][1], e["box"][3] - e["box"][1])
                if x_touch and y_over:
                    d = dict(d, box=[min(d["box"][0], e["box"][0]), min(d["box"][1], e["box"][1]), max(d["box"][2], e["box"][2]), max(d["box"][3], e["box"][3])], conf=max(d["conf"], e["conf"]))
                    used[j] = True
        out.append(d)
    return out


def detect(model, img, conf=0.25):
    """img: grayscale or BGR numpy array. Returns list of {cls, conf, box=[x0,y0,x1,y1]} in full-image pixels."""
    if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    H, W = img.shape[:2]; tiles, offs = [], []
    for y in starts(H):
        for x in starts(W):
            tiles.append(img[y:y + T, x:x + T]); offs.append((x, y))
    dets = []
    for i in range(0, len(tiles), 32):
        for r, (ox, oy) in zip(model.predict(tiles[i:i + 32], imgsz=IMGSZ, conf=conf, verbose=False), offs[i:i + 32]):
            for b in r.boxes:
                x0, y0, x1, y1 = b.xyxy[0].tolist()
                dets.append({"cls": model.names[int(b.cls)], "conf": round(float(b.conf), 3), "box": [round(x0 + ox), round(y0 + oy), round(x1 + ox), round(y1 + oy)]})
    return merge(dets)


def draw(img, dets):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    names = sorted({d["cls"] for d in dets})
    for d in dets:
        c = COLORS[names.index(d["cls"]) % len(COLORS)]
        x0, y0, x1, y1 = d["box"]; cv2.rectangle(out, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), c, 1)
        cv2.putText(out, f"{d['cls']} {d['conf']:.2f}", (x0, max(10, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
    return out


def zoom_crops(img, dets, pad=60, out_size=240):
    """Return a list of (caption, RGB-uint8 image) zoomed crops, one per detection, for easy viewing."""
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    H, W = bgr.shape[:2]
    crops = []
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
        crop = bgr[cy0:cy1, cx0:cx1].copy()
        if crop.size == 0:
            continue
        bx0, by0, bx1, by1 = x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0
        cv2.rectangle(crop, (bx0, by0), (bx1, by1), (0, 0, 255), 1)
        scale = max(1, out_size // max(crop.shape[:2]))
        crop = cv2.resize(crop, (crop.shape[1] * scale, crop.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crops.append((f"{d['cls']} {d['conf']:.2f} @ ({x0},{y0})", crop_rgb))
    return crops


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("source"); ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out", default="predictions"); a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights); os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.source, "*.png")) + glob.glob(os.path.join(a.source, "*.jpg"))) if os.path.isdir(a.source) else [a.source]
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if img is None: print("could not read", f); continue
        t0 = time.time(); dets = detect(model, img, a.conf); ms = (time.time() - t0) * 1000
        base = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(a.out, base + "_pred.png"), draw(img, dets))
        json.dump(dets, open(os.path.join(a.out, base + "_pred.json"), "w"), indent=1)
        for i, (caption, crop) in enumerate(zoom_crops(img, dets)):
            cv2.imwrite(os.path.join(a.out, f"{base}_crop{i}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(f"{os.path.basename(f)}: {len(dets)} detections, {ms:.0f} ms  -> {a.out}/{base}_pred.png (+ {len(dets)} zoom crops)")


if __name__ == "__main__":
    main()
