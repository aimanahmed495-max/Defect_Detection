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

Final model: **YOLO11n**, trained on the oversampled + vertical-flip augmented dataset (`yolo11n_aug`), averaged across
3-fold cross-validation. Nano had a higher average mAP50 than small and medium in the comparisons run on this dataset,
so it was the final pick (5.5 MB, ~1.8 ms/tile on Apple Silicon GPU via MPS — not separately benchmarked on CPU).

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| fuzzy_ball | 0.74 | 0.66 | 0.72 |
| cut_selvage | 0.88 | 0.39 | 0.40 |
| broken_pick | 0.94 | 0.15 | 0.24 |
| nep | 0.47 | 0.16 | 0.20 |
| broken_end | 0.01 | 0.11 | 0.02 |
| **All (mean)** | **0.61** | **0.29** | **0.31** |

A 2-seed stability check on this same config (re-running with 2 additional random seeds) gave mAP50 of 0.314 / 0.309 / 0.289
(spread 0.025), confirming the ~0.30 mean is a real, reproducible result and not a lucky split — this is the number we
report, not the single best fold (0.429, used for the live demo checkpoint).

**Why nano, not small/medium:** averaged across folds, YOLO11n scored higher than YOLO11s both without augmentation
(0.204 vs. 0.192) and with oversample+flip (0.314 vs. 0.277), and higher than YOLO11m without augmentation on the two
folds medium was run on (0.189 vs. 0.164). Results on individual folds vary. With only ~245 strips, more parameters
didn't help on average, and nano is ~7x faster and smaller than medium for deployment.

**Augmentation ablation:** crop-only, oversample-only, flip-only, and oversample+flip were each tested. Oversampling rare
classes drove almost all of the gain (flip alone performed *worse* than baseline, 0.137 vs. 0.204) — the combined
"oversample+flip" name slightly overstates flip's contribution, which is noted here for honesty rather than claiming a
clean combined effect.

See full per-run numbers in `results/summary.csv`.

**Classical baseline (for context):** a simple pixel-intensity anomaly detector (flagging pixels above a quantile
threshold learned from defect-free images only, no training labels used) was also run as a non-learned reference point.
Best result across all folds and thresholds tried: precision 0.12, recall 0.24, F1 0.16 (fold 2, q=0.999), with 100+
false positives per fold at every threshold, and it essentially never detects broken_end or nep (0% recall in almost
every fold/threshold combination). Full numbers in `results/anomaly_baseline.csv`. This isn't a fair apples-to-apples
comparison to YOLO's mAP50 (different metric, no class-specific tuning for the baseline), but it illustrates why a
learned, class-aware detector is worth the extra complexity over a purely statistical approach here.

### Error analysis

Three representative, non-cherry-picked failure modes from the test set (fold 2, same fold as the deployed checkpoint):

1. **Classification confusion, correct localization** — `archive/Defect_images/0022_019_02.png` has a true fuzzy_ball
   defect. The model finds it at the exact right location but labels it "nep" (0.58 confidence). Localization works;
   class identity between visually similar small-point defects does not always.

2. **Precision collapse on broken_end** — `archive/Defect_images/0002_002_00.png` has one true broken_end defect at
   x≈3942-3997. The model does detect it there (0.58 confidence, right location) — but also fires 74 more "broken_end"
   boxes scattered across almost the entire image width, all at similar confidence (0.25-0.70). The true detection is
   statistically indistinguishable from the noise by confidence alone. This matches the class's measured precision
   (0.01): broken_end has apparently learned a generic "vertical line" texture cue rather than the specific defect,
   and needs more training examples or a class-specific confidence calibration before it's usable standalone.

3. **Fragmented detection of a long defect** — `archive/Defect_images/0075_010_03.png` has one true broken_pick defect
   spanning almost the entire 4096px image width as a single continuous region. The model detects 5 disconnected
   low-confidence fragments (0.26-0.34) with gaps between them instead of one continuous box. Each 256px tile only
   sees a thin sliver of the defect, so per-tile confidence stays weak, and the current tile-merge logic doesn't
   bridge the gaps between distant fragments. A defect-aware merge step (or feeding wider context per tile) would
   likely help.

**Caveat:** the test set is tiny (single digits to low tens of boxes per class per fold), so individual percentages
above are noisy; the consistent pattern across all 3 folds (fuzzy_ball and cut_selvage reliable, nep/broken_pick/
broken_end weak and unstable) is the trustworthy signal, not any single fold's exact number.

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

Two options, both using the full-strip tiling + stitching pipeline (`predict.py`):

**CLI** — tiles the image, runs YOLO on each tile, stitches boxes back to full-image coordinates, draws them, and
saves zoomed-in crops of each detection:
```bash
pip install -r requirements.txt
python predict.py path/to/image.png --weights weights/best.pt --conf 0.4
# -> predictions/<name>_pred.png, _pred.json, and a _crop{i}.png per detection
```

**Web demo (Gradio)** — upload an image, adjust the confidence slider, see predictions + zoomed crops in the browser:
```bash
python app.py
# -> http://localhost:7860
```
The same app is hosted as a public Hugging Face Space (no install needed): https://huggingface.co/spaces/AimanAhmed495/DefectDetection.

## Layout
`src/` scripts, `splits/` saved image lists, `results/` metrics, `slides/` presentation, `runs/` training output (not committed).
