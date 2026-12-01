#!/usr/bin/env bash
# YOLO26l, the brief's preferred model size, trained last with whatever GPU time is left before
# the deadline. Ultralytics' `time` mode fits the LR schedule to that budget instead of a fixed
# epoch count, so a short run still finishes its schedule (warmup -> decay -> no-mosaic epochs).
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
TGT=data/processed/target_yolo/data.yaml
STOP_AT=${STOP_AT:-"2026-12-02 03:30"}  # leaves time for the final benchmark, report and slides

budget=$($PY -c "
import datetime as d, sys
left = (d.datetime.strptime(sys.argv[1], '%Y-%m-%d %H:%M') - d.datetime.now()).total_seconds() / 3600
print(round(min(6.0, left - 0.3), 2))" "$STOP_AT")

if [[ -e runs/target/l_coco/weights/best.pt ]]; then
  echo "[skip] train_tgt_l_coco"
elif $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 1.5 else 1)" "$budget"; then
  echo "[$(date '+%F %T')] start train_tgt_l_coco (budget ${budget} h)"
  $PY scripts/train_detector.py --data $TGT --model weights/yolo26l.pt --time "$budget" --epochs 30 \
    --imgsz 640 --batch 8 --workers 8 --project runs/target --name l_coco > logs/train_tgt_l_coco.log 2>&1
  echo "[$(date '+%F %T')] end   train_tgt_l_coco (exit $?)"
else
  echo "[$(date '+%F %T')] skip train_tgt_l_coco: only ${budget} h left before ${STOP_AT}"
  exit 0
fi

if [[ -e runs/target/l_coco/weights/best.pt ]]; then
  $PY scripts/benchmark.py --data $TGT --out results/transfer_learning_l --latency-images 50 \
    --variant tl_l_coco=runs/target/l_coco/weights/best.pt@cuda > logs/benchmark_tl_l.log 2>&1
  echo "large-model benchmark exit $?"
  $PY scripts/make_report.py > logs/make_report.log 2>&1
  echo "report exit $?"
fi
