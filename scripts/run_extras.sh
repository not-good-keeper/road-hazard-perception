#!/usr/bin/env bash
# Extra jobs run at the start of run_benchmarks.sh (after phase 2 training/export).
# Kept separate so they can be added while the phase-1/2 queues are already running.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
TGT=data/processed/target_yolo/data.yaml
B=runs/target/$(cat runs/target/deployment_candidate.txt 2>/dev/null || echo m_coco)/weights/best.pt

run() {
  local name=$1 marker=$2; shift 2
  if [[ -e "$marker" ]]; then echo "[skip] $name"; return 0; fi
  echo "[$(date '+%F %T')] start $name"
  "$@" > "logs/$name.log" 2>&1
  echo "[$(date '+%F %T')] end   $name (exit $?)"
}

# Knowledge distillation: YOLO26n student learns from the YOLO26m target detector.
run train_tgt_n_kd runs/target/n_kd/weights/best.pt \
  $PY scripts/train_detector.py --data $TGT --model weights/yolo26n.pt --distill $B --epochs ${EPOCHS:-30} \
    --imgsz 640 --batch 16 --workers 8 --project runs/target --name n_kd
run export_nano_kd weights/export/nano_kd/manifest.json \
  $PY scripts/quantize_export.py --weights runs/target/n_kd/weights/best.pt --data $TGT --out weights/export/nano_kd
