#!/usr/bin/env bash
# Sequential GPU job queue for the whole showcase. Safe to re-run: a job whose
# output already exists is skipped, so an interrupted queue resumes where it stopped.
#
#   bash scripts/run_pipeline.sh            # everything
#   bash scripts/run_pipeline.sh train      # only jobs whose name contains "train"
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
TGT=data/processed/target_yolo/data.yaml
BDD=data/processed/bdd100k_yolo/subset.yaml
EP=${EPOCHS:-30}
FILTER=${1:-}
mkdir -p logs

run() {  # run <name> <done-marker> <command...>
  local name=$1 marker=$2; shift 2
  [[ -n "$FILTER" && "$name" != *"$FILTER"* ]] && return 0
  if [[ -e "$marker" ]]; then echo "[skip] $name"; return 0; fi
  echo "[$(date '+%F %T')] start $name"
  "$@" > "logs/$name.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] end   $name (exit $rc)"
  return 0
}

T="$PY scripts/train_detector.py --imgsz 640 --batch 16 --workers 8"

# 1. Transfer learning: COCO-pretrained YOLO26m -> cones / barriers / stop signs
run train_tgt_m_coco runs/target/m_coco/weights/best.pt \
  $T --data $TGT --model weights/yolo26m.pt --epochs $EP --project runs/target --name m_coco

# 2. Road-domain adaptation on BDD100K (20k-image subset), then staged transfer to the target
run bdd_subset data/processed/bdd100k_yolo/subset.yaml \
  $PY scripts/make_subset.py --train 20000 --val 2500
run train_bdd_m runs/bdd/m/weights/best.pt \
  $T --data $BDD --model weights/yolo26m.pt --epochs 12 --project runs/bdd --name m
run train_tgt_m_bdd runs/target/m_bdd/weights/best.pt \
  $T --data $TGT --model runs/bdd/m/weights/best.pt --epochs $EP --project runs/target --name m_bdd

# 3. Transfer-learning ablations: frozen backbone, and no pretraining at all
run train_tgt_m_freeze runs/target/m_freeze10/weights/best.pt \
  $T --data $TGT --model weights/yolo26m.pt --freeze 10 --epochs $EP --project runs/target --name m_freeze10
run train_tgt_m_scratch runs/target/m_scratch/weights/best.pt \
  $T --data $TGT --model yolo26m.yaml --epochs $EP --project runs/target --name m_scratch

# 4. Small-model reference for the compression comparison
run train_tgt_n_coco runs/target/n_coco/weights/best.pt \
  $T --data $TGT --model yolo26n.pt --epochs $EP --project runs/target --name n_coco
