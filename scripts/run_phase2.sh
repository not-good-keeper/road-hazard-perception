#!/usr/bin/env bash
# Phase 2: compression of the best transfer-learned detector.
#   prune sensitivity sweep -> structured / unstructured pruning + fine-tune ->
#   ONNX / OpenVINO / TensorRT export with INT8 quantization -> benchmark everything.
# Waits for the phase-1 training queue (Windows PID given as $1) to finish first.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
TGT=data/processed/target_yolo/data.yaml
mkdir -p logs
$PY -c "import subprocess,sys; subprocess.Popen([sys.executable.replace('python.exe','pythonw.exe'), 'scripts/keep_awake.py', '$(cat /proc/$$/winpid)'])"

if [[ -n "${1:-}" ]]; then
  echo "[$(date '+%F %T')] waiting for phase-1 PID $1"
  while tasklist //FI "PID eq $1" 2>/dev/null | grep -q "$1"; do sleep 60; done
fi

run() {  # run <name> <done-marker> <command...>
  local name=$1 marker=$2; shift 2
  if [[ -e "$marker" ]]; then echo "[skip] $name"; return 0; fi
  echo "[$(date '+%F %T')] start $name"
  "$@" > "logs/$name.log" 2>&1
  echo "[$(date '+%F %T')] end   $name (exit $?)"
}

# The first phase-1 run was written under runs/detect/ by a py3.9 path quirk; move it home.
if [[ -d runs/detect/runs/target/m_coco && ! -e runs/target/m_coco ]]; then
  mkdir -p runs/target && mv runs/detect/runs/target/m_coco runs/target/m_coco
fi

# Deployment candidate = the better of COCO->target and COCO->BDD->target (mAP50-95).
BEST=$($PY - <<'EOF'
import csv, os
best, score = None, -1
for run in ("m_coco", "m_bdd"):
    f = "runs/target/%s/results.csv" % run
    if os.path.exists(f) and os.path.exists("runs/target/%s/weights/best.pt" % run):
        rows = list(csv.DictReader(open(f)))
        s = max(float(r["metrics/mAP50-95(B)"]) for r in rows)
        if s > score:
            best, score = run, s
print(best)
EOF
)
echo "deployment candidate: $BEST"
W=runs/target/$BEST/weights/best.pt
echo "$BEST" > runs/target/deployment_candidate.txt

run prune_sweep runs/prune/sweep/sweep.json \
  $PY scripts/prune.py sweep --weights $W --data $TGT
run prune_struct30 runs/prune/structured_0.30/prune_summary.json \
  $PY scripts/prune.py structured --weights $W --data $TGT --ratio 0.3 --epochs 15
run prune_struct50 runs/prune/structured_0.50/prune_summary.json \
  $PY scripts/prune.py structured --weights $W --data $TGT --ratio 0.5 --epochs 15
run prune_unstr50 runs/prune/unstructured_0.50/prune_summary.json \
  $PY scripts/prune.py unstructured --weights $W --data $TGT --sparsity 0.5 --epochs 8

# Quantize / export: the dense baseline, the 30%-pruned model, and the nano reference.
run export_base weights/export/base/manifest.json \
  $PY scripts/quantize_export.py --weights $W --data $TGT --out weights/export/base
run export_pruned30 weights/export/pruned30/manifest.json \
  $PY scripts/quantize_export.py --weights runs/prune/structured_0.30/weights/best.pt --data $TGT --out weights/export/pruned30
run export_nano weights/export/nano/manifest.json \
  $PY scripts/quantize_export.py --weights runs/target/n_coco/weights/best.pt --data $TGT --out weights/export/nano

echo "[$(date '+%F %T')] phase 2 training/export done; run scripts/run_benchmarks.sh next"
bash scripts/run_benchmarks.sh
