"""Export a trained detector to deployment formats and quantize it.

Variants produced (each skipped gracefully if its toolchain is unavailable):
  fp16_pt      PyTorch weights stored in half precision (Ultralytics default checkpoint)
  onnx_fp32    ONNX graph, FP32
  onnx_int8    ONNX Runtime static post-training quantization (QDQ, per-channel INT8 weights,
               INT8 activations calibrated on real training images) - CPU target
  openvino_int8  OpenVINO + NNCF post-training INT8 - Intel CPU / edge target
  trt_fp16     TensorRT FP16 engine - NVIDIA GPU / Jetson target
  trt_int8     TensorRT INT8 engine with entropy calibration - NVIDIA GPU / Jetson target

Example:
    python scripts/quantize_export.py --weights runs/target/m_bdd/weights/best.pt \
        --data data/processed/target_yolo/data.yaml --out weights/export/m_bdd
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import traceback
from pathlib import Path

import numpy as np
import yaml


def letterbox(img, size: int):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out


def calibration_images(data_yaml: Path, n: int, seed: int = 0) -> list[Path]:
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(cfg["path"])
    train = root / cfg["train"]
    if train.suffix == ".txt":
        files = [Path(l) for l in train.read_text().split()]
    else:
        files = sorted(train.glob("*.jpg"))
    random.Random(seed).shuffle(files)
    return files[:n]


class OrtCalibrationReader:
    def __init__(self, files, input_name: str, imgsz: int):
        import cv2
        self.cv2 = cv2
        self.files = iter(files)
        self.name = input_name
        self.imgsz = imgsz

    def get_next(self):
        f = next(self.files, None)
        if f is None:
            return None
        img = self.cv2.imread(str(f))[:, :, ::-1]
        x = letterbox(img, self.imgsz).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return {self.name: np.ascontiguousarray(x)}


def onnx_int8(onnx_fp32: Path, out_path: Path, data: Path, imgsz: int, n_calib: int) -> Path:
    import onnx
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = out_path.with_name(out_path.stem + "_pre.onnx")
    quant_pre_process(str(onnx_fp32), str(pre), skip_symbolic_shape=True)
    model = onnx.load(str(pre))
    input_name = model.graph.input[0].name
    # Quantize only the convolutional feature extractor: the final box-decoding and
    # top-k selection operate on coordinates and scores where INT8 rounding hurts most.
    nodes_to_exclude = [n.name for n in model.graph.node
                        if n.op_type not in ("Conv", "MatMul", "Gemm")]
    conv_nodes = [n.name for n in model.graph.node if n.op_type == "Conv"]
    # Keep the detection-head output convolutions in FP32 too (last 6 Conv nodes).
    nodes_to_exclude += conv_nodes[-6:]
    reader = OrtCalibrationReader(calibration_images(data, n_calib), input_name, imgsz)
    quantize_static(
        str(pre), str(out_path), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=nodes_to_exclude,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    # Keep Ultralytics metadata (class names, stride, imgsz) so the file stays loadable by YOLO().
    src, dst = onnx.load(str(onnx_fp32)), onnx.load(str(out_path))
    del dst.metadata_props[:]
    dst.metadata_props.extend(src.metadata_props)
    onnx.save(dst, str(out_path))
    pre.unlink(missing_ok=True)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--calib", type=int, default=300, help="Calibration images for INT8")
    p.add_argument("--only", nargs="*", default=None,
                   help="Subset of: onnx_fp32 onnx_int8 openvino_int8 trt_fp16 trt_int8")
    a = p.parse_args()

    from ultralytics import YOLO

    a.out.mkdir(parents=True, exist_ok=True)
    weights = Path(a.weights)
    want = set(a.only or ["onnx_fp32", "onnx_int8", "openvino_fp32", "openvino_int8", "trt_fp16", "trt_int8"])
    manifest = {}
    manifest_path = a.out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    def stage(name, fn):
        if name not in want:
            return
        try:
            path = fn()
            manifest[name] = str(Path(path).resolve())
            print("[ok] {} -> {}".format(name, path))
        except Exception as exc:  # keep going: each backend is optional
            manifest[name] = "FAILED: {}".format(exc)
            traceback.print_exc()
        manifest_path.write_text(json.dumps(manifest, indent=2))

    def export(fmt, tag, **kw):
        # Ultralytics writes exports next to the weights; copy each one into --out.
        work = a.out / "_work_{}".format(tag)
        work.mkdir(exist_ok=True)
        local = work / weights.name
        shutil.copy2(weights, local)
        res = YOLO(str(local)).export(format=fmt, imgsz=a.imgsz, data=str(a.data), batch=1, **kw)
        res = Path(res)
        dest = a.out / (tag + (res.suffix if res.is_file() else "_openvino_model" if fmt == "openvino" else ""))
        if dest.exists():
            shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
        shutil.move(str(res), str(dest))
        return dest

    stage("onnx_fp32", lambda: export("onnx", "onnx_fp32", simplify=True, dynamic=False, device="cpu"))
    stage("onnx_int8", lambda: onnx_int8(a.out / "onnx_fp32.onnx", a.out / "onnx_int8.onnx",
                                         a.data, a.imgsz, a.calib))
    stage("openvino_fp32", lambda: export("openvino", "openvino_fp32", device="cpu"))
    stage("openvino_int8", lambda: export("openvino", "openvino_int8", int8=True, fraction=0.05, device="cpu"))
    stage("trt_fp16", lambda: export("engine", "trt_fp16", half=True, workspace=4, device=0))
    stage("trt_int8", lambda: export("engine", "trt_int8", int8=True, workspace=4, fraction=0.05, device=0))
    for w in a.out.glob("_work_*"):
        shutil.rmtree(w, ignore_errors=True)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
