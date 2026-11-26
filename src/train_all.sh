#!/usr/bin/env bash
# Queue of all training + test evaluations, run one after another on the Mac GPU.
# Usage (from repo root, venv active):  caffeinate -i bash src/train_all.sh
# Re-running skips finished runs. Override epochs with EPOCHS=50 bash src/train_all.sh
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"; EPOCHS="${EPOCHS:-100}"; DEVICE="${DEVICE:-mps}"
mkdir -p runs/logs
run() {  # run <model> <dataset-dir-name> <run-name>
  local model="$1" ds="$2" name="$3" data="$ROOT/data/yolo/$2/data.yaml"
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
}
# 1) main comparison: nano and small on 3-fold CV
for fold in 0 1 2; do run yolo11n kfold3_fold$fold yolo11n_fold$fold; done
for fold in 0 1 2; do run yolo11s kfold3_fold$fold yolo11s_fold$fold; done
# 2) generalization to unseen fabric (nano only)
for fab in 01 02 03; do run yolo11n lofo_fabric$fab yolo11n_lofo$fab; done
# 3) fixed holdout (nano only)
run yolo11n holdout yolo11n_holdout
# 4) does a bigger model help? medium YOLO on two folds (last, so it can be skipped if short on time)
for fold in 0 1; do run yolo11m kfold3_fold$fold yolo11m_fold$fold; done
echo "=== ALL DONE ($(date +%H:%M))"
