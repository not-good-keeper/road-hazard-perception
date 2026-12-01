#!/usr/bin/env bash
# Benchmark every model variant that exists. Run on an otherwise idle machine:
# latency numbers are only meaningful without training jobs competing for CPU/GPU.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[[ -f scripts/run_extras.sh ]] && bash scripts/run_extras.sh
TGT=data/processed/target_yolo/data.yaml
OUT=${OUT:-results/benchmark}
args=()
add() {  # add <name> <path> <device>
  [[ -e "$2" ]] && args+=(--variant "$1=$2@$3") || echo "missing $1 ($2)"
}
B=runs/target/$(cat runs/target/deployment_candidate.txt 2>/dev/null || echo m_coco)/weights/best.pt
E=weights/export

# --- GPU (RTX 3060): PyTorch FP16 vs TensorRT FP16 / INT8, dense vs pruned vs nano
add base_pt_fp16            $B                                         cuda
add base_trt_fp16           $E/base/trt_fp16.engine                    cuda
add base_trt_int8           $E/base/trt_int8.engine                    cuda
add pruned30_pt_fp16        runs/prune/structured_0.30/weights/best.pt cuda
add pruned30_trt_fp16       $E/pruned30/trt_fp16.engine                cuda
add pruned30_trt_int8       $E/pruned30/trt_int8.engine                cuda
add pruned50_pt_fp16        runs/prune/structured_0.50/weights/best.pt cuda
add sparse50_pt_fp16        runs/prune/unstructured_0.50/weights/best.pt cuda
add nano_pt_fp16            runs/target/n_coco/weights/best.pt         cuda
add nano_trt_int8           $E/nano/trt_int8.engine                    cuda
add nano_kd_pt_fp16         runs/target/n_kd/weights/best.pt           cuda
add nano_kd_trt_int8        $E/nano_kd/trt_int8.engine                 cuda
# --- CPU (Ryzen 5 5500): edge-style deployment
add base_pt_cpu             $B                                         cpu
add base_onnx_fp32_cpu      $E/base/onnx_fp32.onnx                     cpu
add base_onnx_int8_cpu      $E/base/onnx_int8.onnx                     cpu
add base_openvino_fp32_cpu  $E/base/openvino_fp32_openvino_model       cpu
add base_openvino_int8_cpu  $E/base/openvino_int8_openvino_model       cpu
add pruned30_openvino_int8_cpu $E/pruned30/openvino_int8_openvino_model cpu
add nano_openvino_int8_cpu  $E/nano/openvino_int8_openvino_model       cpu
add nano_kd_openvino_int8_cpu $E/nano_kd/openvino_int8_openvino_model  cpu

$PY scripts/benchmark.py --data $TGT --out $OUT "${args[@]}" > logs/benchmark.log 2>&1
echo "benchmark exit $?"

# Transfer-learning comparison: accuracy of each training strategy (GPU, same val set).
args=()
for r in m_coco m_bdd m_freeze10 m_scratch n_coco n_kd; do add "tl_$r" runs/target/$r/weights/best.pt cuda; done
$PY scripts/benchmark.py --data $TGT --out results/transfer_learning --latency-images 50 "${args[@]}" > logs/benchmark_tl.log 2>&1
echo "transfer benchmark exit $?"
$PY scripts/select_demo_images.py > logs/distance_demo.log 2>&1
$PY scripts/distance.py --weights $B --source results/demo_images.txt \
  --camera configs/camera_nuscenes_front.yaml --out results/distance_demo >> logs/distance_demo.log 2>&1
echo "distance demo exit $?"
$PY scripts/make_report.py > logs/make_report.log 2>&1
echo "report exit $?"

# Largest model last, only if time remains before the deadline.
bash scripts/run_large.sh
