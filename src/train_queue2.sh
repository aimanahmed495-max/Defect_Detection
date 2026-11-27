#!/usr/bin/env bash
# Augmentation ablation queue (nano unless noted), 3 folds each, tested on the ORIGINAL test tiles. Finished runs are skipped.
#   1 yolo11n_aug_fold*   oversampled crops + flipud=0.5   (both)
#   2 yolo11n_flip_fold*  plain tiles       + flipud=0.5   (flip only)
#   3 yolo11n_over_fold*  oversampled crops, no flip       (oversampling only)
#   4 yolo11s_aug_fold*   small model, oversampled crops + flipud=0.5 (optional, slowest; last)
# Usage (from repo root, venv active):  caffeinate -i bash src/train_queue2.sh
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"; EPOCHS="${EPOCHS:-100}"; DEVICE="${DEVICE:-mps}"; mkdir -p runs/logs
run() {  # run <model> <dataset-prefix> <run-prefix> <extra train args...>
  local model="$1" dsp="$2" rp="$3"; shift 3
  for fold in 0 1 2; do
    local name="${rp}_fold${fold}" data="$ROOT/data/yolo/${dsp}_fold${fold}/data.yaml"
    if [ ! -f "$ROOT/runs/${name}/weights/best.pt" ]; then
      echo "=== TRAIN $name ($(date +%H:%M))"
      yolo detect train model=${model}.pt data="$data" imgsz=640 epochs=$EPOCHS batch=16 device=$DEVICE \
        project="$ROOT/runs" name="$name" exist_ok=True seed=0 "$@" > "runs/logs/${name}_train.log" 2>&1
    fi
    if [ -f "$ROOT/runs/${name}/weights/best.pt" ] && [ ! -f "$ROOT/runs/${name}_test/confusion_matrix.png" ]; then
      echo "=== TEST  $name ($(date +%H:%M))"
      yolo detect val model="$ROOT/runs/${name}/weights/best.pt" data="$data" split=test imgsz=640 device=$DEVICE \
        project="$ROOT/runs" name="${name}_test" exist_ok=True plots=True > "runs/logs/${name}_test.log" 2>&1
    fi
  done
}
run yolo11n kfold3aug yolo11n_aug  flipud=0.5
run yolo11n kfold3    yolo11n_flip flipud=0.5
run yolo11n kfold3aug yolo11n_over
run yolo11s kfold3aug yolo11s_aug  flipud=0.5
echo "=== QUEUE DONE ($(date +%H:%M))"
