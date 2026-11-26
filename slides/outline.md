# Slide outline (stakeholder pitch: "ready for the production line?")

1. **Problem and goal**: detect and locate fabric defects on a line; cost of a missed defect vs a false alarm.
2. **Data**: 245 strips, 7 fabrics, 106 defective (12 types) / 140 clean; masks give pixel locations. Picked 5 classes; why the rest were dropped (< 8 images).
3. **What the data taught us**: defect size varies ~100x (7 px fuzzy ball to ~1400 px broken pick); class and fabric imbalance (fuzzy ball: 23 of 39 on one fabric).
4. **Approach**: tile 256x256 with overlap, upscale to 640; boxes from masks; split by image before tiling to avoid leakage.
5. **Models compared**: YOLO nano / small / medium + classical anomaly baseline. Why these, why not bigger.
6. **Evaluation design**: 3-fold CV (main), leave-one-fabric-out (new fabric), holdout; metrics: precision, recall, mAP50, confusion matrix, location accuracy (IoU).
7. **Results**: comparison table (model x precision / recall / mAP50 / inference ms / size MB) with spread across folds. [FILL IN]
8. **Error analysis**: what fails and why (tiny defects, edge-cut boxes, rare classes, unseen fabric). Example predicted images incl. failures. [FILL IN]
9. **Why the classical baseline fails**: weave texture drowns tiny defects; keep as the cheap pre-filter idea (hybrid prototype / future work).
10. **Production readiness**: hardware and latency, cost per inspection, thresholds (favor recall vs false alarms), monitoring and drift, operator feedback loop and retraining. [see slides notes]
11. **Limitations and next steps**: more data for rare classes, higher-res or native-size tiles, PatchCore-style anomaly model, hybrid classical + YOLO, per-fabric calibration, hosted demo.
12. **How to run it**: repo link, reproduce steps, example inference.
