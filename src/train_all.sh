#!/usr/bin/env bash
# Train YOLO nano + small on each 3-fold split, then evaluate each on that fold's TEST tiles.
# Usage (from repo root, venv active):  caffeinate -i bash src/train_all.sh
# Re-running skips finished runs. Override epochs with EPOCHS=50 bash src/train_all.sh
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"; EPOCHS="${EPOCHS:-100}"; DEVICE="${DEVICE:-mps}"
mkdir -p runs/logs
for model in yolo11n yolo11s; do
  for fold in 0 1 2; do
    name="${model}_fold${fold}"; data="$ROOT/data/yolo/kfold3_fold${fold}/data.yaml"
    if [ ! -f "$ROOT/runs/${name}/weights/best.pt" ]; then
      echo "=== TRAIN $name ($(date +%H:%M))"
      yolo detect train model=${model}.pt data="$data" imgsz=640 epochs=$EPOCHS batch=16 device=$DEVICE \
        project="$ROOT/runs" name="$name" exist_ok=True seed=0 > "runs/logs/${name}_train.log" 2>&1
    fi
    if [ -f "$ROOT/runs/${name}/weights/best.pt" ] && [ ! -f "$ROOT/runs/${name}_test/confusion_matrix.png" ]; then
      echo "=== TEST  $name ($(date +%H:%M))"
      yolo detect val model="$ROOT/runs/${name}/weights/best.pt" data="$data" split=test imgsz=640 device=$DEVICE \
        project="$ROOT/runs" name="${name}_test" exist_ok=True plots=True > "runs/logs/${name}_test.log" 2>&1
    fi
  done
done
echo "=== ALL DONE ($(date +%H:%M))"
