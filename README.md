# Defect_Detection

Fabric defect detection on the [AITEX Fabric Image Database](https://www.kaggle.com/datasets/nexuswho/aitex-fabric-image-database)
(245 strips, 7 fabrics, 4096x256 px). Detects and locates five defect classes with YOLO, compared against a
classical anomaly baseline. Built as an interview case study.

**Dataset credit:** Silvestre-Blanes et al., *AFID: a public fabric image database for defect detection*, AUTEX Research Journal, 2019.
License CC BY-NC-ND 4.0. The dataset is not included in this repo; download it from Kaggle into `archive/`.

## Approach (short)
- **Classes:** fuzzy ball, nep, broken pick (core); cut selvage, broken end (stretch). Classes with < 8 images are excluded.
- **Tiling:** each strip is cut into 256x256 tiles (25% overlap) and upscaled to 640 for training, because defects range
  from ~7 px (fuzzy ball) to ~1400 px wide (broken pick).
- **Splits:** by whole image *before* tiling (no leakage): stratified 3-fold CV (main), leave-one-fabric-out, fixed holdout.
- **Models:** YOLO11 nano / small (3-fold), medium (2 folds), leave-one-fabric-out and holdout on nano; classical anomaly baseline trained on defect-free images only.
- **Labels:** boxes from mask connected components; partial boxes at tile edges are kept if >= 40% visible.

## Results
_To be filled in from `runs/` after training: per-class precision / recall / mAP50, confusion matrices, inference time, model size._

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install ultralytics opencv-python numpy
# download AITEX from Kaggle and unzip so that archive/Defect_images, archive/Mask_images, archive/NODefect_images exist
python3 src/inspect_masks.py                      # mask sanity check + stats
python3 src/make_splits.py                        # splits/*.json
python3 src/make_yolo_dataset.py --split kfold3 --qa
python3 src/make_yolo_dataset.py --split holdout
python3 src/make_yolo_dataset.py --split lofo --fabrics 1 2 3
bash src/train_all.sh                             # trains + evaluates every run (Apple GPU: DEVICE=mps, else DEVICE=cpu)
python3 src/anomaly_baseline.py                   # classical baseline
```

## Run inference locally
```bash
yolo detect predict model=runs/yolo11n_fold0/weights/best.pt source=<tiles or images> imgsz=640 conf=0.25 save=True
```
_(Full-strip inference script that tiles, predicts and stitches boxes back: TODO.)_

## Layout
`src/` scripts, `splits/` saved image lists, `results/` metrics, `slides/` presentation, `runs/` training output (not committed).
