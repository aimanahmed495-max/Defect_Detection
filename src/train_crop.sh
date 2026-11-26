#!/usr/bin/env bash
# Nano YOLO with defect-centered crop augmentation on the 3 folds; evaluated on the ORIGINAL test tiles.
# Usage (from repo root, venv active):  caffeinate -i bash src/train_crop.sh
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"; EPOCHS="${EPOCHS:-100}"; DEVICE="${DEVICE:-mps}"; mkdir -p runs/logs
for fold in 0 1 2; do
  name="yolo11n_crop_fold${fold}"; data="$ROOT/data/yolo/kfold3crop_fold${fold}/data.yaml"
  if [ ! -f "$ROOT/runs/${name}/weights/best.pt" ]; then
    echo "=== TRAIN $name ($(date +%H:%M))"
    yolo detect train model=yolo11n.pt data="$data" imgsz=640 epochs=$EPOCHS batch=16 device=$DEVICE \
      project="$ROOT/runs" name="$name" exist_ok=True seed=0 > "runs/logs/${name}_train.log" 2>&1
  fi
  if [ -f "$ROOT/runs/${name}/weights/best.pt" ] && [ ! -f "$ROOT/runs/${name}_test/confusion_matrix.png" ]; then
    echo "=== TEST  $name ($(date +%H:%M))"
    yolo detect val model="$ROOT/runs/${name}/weights/best.pt" data="$data" split=test imgsz=640 device=$DEVICE \
      project="$ROOT/runs" name="${name}_test" exist_ok=True plots=True > "runs/logs/${name}_test.log" 2>&1
  fi
done
echo "=== CROP RUNS DONE ($(date +%H:%M))"
