#!/usr/bin/env bash
# Seed-stability check: re-run the best config (oversampled crops + flipud=0.5, nano) on all 3 folds with 2 NEW seeds.
# Tested on the ORIGINAL test tiles so numbers compare with the seed-0 runs (yolo11n_aug_fold*). Finished runs are skipped.
# Usage (from repo root, venv active):  caffeinate -i bash src/train_seeds.sh
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"; EPOCHS="${EPOCHS:-100}"; DEVICE="${DEVICE:-mps}"; mkdir -p runs/logs
for seed in 1 2; do
  for fold in 0 1 2; do
    name="yolo11n_aug_s${seed}_fold${fold}"; data="$ROOT/data/yolo/kfold3aug_fold${fold}/data.yaml"
    if [ ! -f "$ROOT/runs/${name}/weights/best.pt" ]; then
      echo "=== TRAIN $name ($(date +%H:%M))"
      yolo detect train model=yolo11n.pt data="$data" imgsz=640 epochs=$EPOCHS batch=16 device=$DEVICE \
        seed=$seed flipud=0.5 project="$ROOT/runs" name="$name" exist_ok=True > "runs/logs/${name}_train.log" 2>&1
    fi
    if [ -f "$ROOT/runs/${name}/weights/best.pt" ] && [ ! -f "$ROOT/runs/${name}_test/confusion_matrix.png" ]; then
      echo "=== TEST  $name ($(date +%H:%M))"
      yolo detect val model="$ROOT/runs/${name}/weights/best.pt" data="$data" split=test imgsz=640 device=$DEVICE \
        project="$ROOT/runs" name="${name}_test" exist_ok=True plots=True > "runs/logs/${name}_test.log" 2>&1
    fi
  done
done
echo "=== SEEDS DONE ($(date +%H:%M))"
