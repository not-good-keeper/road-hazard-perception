"""Compare model variants on accuracy, size, parameters, FLOPs and latency.

Each variant is `name=path[@device]`, where device is `cuda` (default) or `cpu`.
Accuracy uses Ultralytics validation on the same validation split for every
variant. Latency is measured on single images (batch 1) after warm-up and
reported as median milliseconds for the model forward pass, plus the full
pre+inference+post pipeline.

Example:
    python scripts/benchmark.py --data data/processed/target_yolo/data.yaml \
        --variant baseline=runs/target/m_bdd/weights/best.pt \
        --variant baseline_cpu=runs/target/m_bdd/weights/best.pt@cpu \
        --variant onnx_int8=weights/export/m_bdd/onnx_int8.onnx@cpu \
        --out results/benchmark_target
"""

from __future__ import annotations

import argparse
import os
import gzip
import json
import statistics
import time
from pathlib import Path

import yaml


def disk_mb(path: Path) -> float:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2 ** 20
    return path.stat().st_size / 2 ** 20


def gzip_mb(path: Path) -> float | None:
    if path.is_dir():
        return None
    return len(gzip.compress(path.read_bytes(), compresslevel=6)) / 2 ** 20


def torch_stats(path: Path, imgsz: int) -> dict:
    if path.suffix != ".pt":
        return {}
    import torch
    from ultralytics import YOLO
    model = YOLO(str(path)).model.float().eval()
    params = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    gflops = None
    try:
        import thop
        x = torch.zeros(1, 3, imgsz, imgsz)
        import copy
        flops = thop.profile(copy.deepcopy(model), inputs=(x,), verbose=False)[0]
        gflops = 2 * flops / 1e9
    except Exception:
        pass
    return {"params_M": params / 1e6, "nonzero_params_M": nonzero / 1e6, "gflops": gflops}


def val_images(data_yaml: Path, n: int) -> list[str]:
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    val = Path(cfg["path"]) / cfg["val"]
    files = [l for l in val.read_text().split()] if val.suffix == ".txt" else \
        sorted(str(p) for p in val.glob("*.jpg"))
    step = max(1, len(files) // n)
    return files[::step][:n]


def latency(path: str, device: str, imgsz: int, images: list[str], half: bool) -> dict:
    from ultralytics import YOLO
    model = YOLO(path, task="detect")
    kw = dict(imgsz=imgsz, device=device, verbose=False, half=half)
    for im in images[:10]:
        model.predict(im, **kw)
    inf, total = [], []
    for im in images:
        t0 = time.perf_counter()
        r = model.predict(im, **kw)[0]
        total.append((time.perf_counter() - t0) * 1000)
        inf.append(r.speed["inference"])
    return {"latency_inference_ms": statistics.median(inf),
            "latency_end_to_end_ms": statistics.median(total),
            "fps_end_to_end": 1000 / statistics.median(total)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--variant", action="append", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--latency-images", type=int, default=200)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/benchmark"))
    a = p.parse_args()

    from ultralytics import YOLO

    a.out.mkdir(parents=True, exist_ok=True)
    results_path = a.out / "benchmark.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    images = val_images(a.data, a.latency_images)

    for spec in a.variant:
        name, _, rest = spec.partition("=")
        path, _, device = rest.partition("@")
        device = device or "cuda"
        dev = "0" if device == "cuda" else "cpu"
        fp = Path(path)
        is_trt = fp.suffix == ".engine"
        half = device == "cuda" and fp.suffix == ".pt"
        row = {"path": str(fp), "device": device, "format": fp.suffix or "dir",
               "size_MB": disk_mb(fp), "gzip_MB": gzip_mb(fp)}
        row.update(torch_stats(fp, a.imgsz))
        print("== {} ({}, {})".format(name, fp, device))
        if not a.skip_val:
            m = YOLO(str(fp), task="detect").val(
                data=str(a.data), imgsz=a.imgsz, batch=1 if fp.suffix != ".pt" else 16,
                device=dev, half=half, plots=False, verbose=False, workers=4,
                project=os.path.abspath(a.out / "val"), name=name, exist_ok=True)
            row.update({"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                        "precision": float(m.box.mp), "recall": float(m.box.mr)})
            row["per_class_mAP50_95"] = {m.names[int(c)]: float(v)
                                         for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}
        row.update(latency(str(fp), dev, a.imgsz, images, half))
        results[name] = row
        results_path.write_text(json.dumps(results, indent=2))
        print(json.dumps(row, indent=2))

    cols = ["device", "format", "size_MB", "gzip_MB", "params_M", "nonzero_params_M", "gflops",
            "mAP50", "mAP50_95", "latency_inference_ms", "latency_end_to_end_ms", "fps_end_to_end"]
    lines = ["| variant | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, row in results.items():
        cells = []
        for c in cols:
            v = row.get(c)
            cells.append("{:.3f}".format(v) if isinstance(v, float) else ("" if v is None else str(v)))
        lines.append("| {} | {} |".format(name, " | ".join(cells)))
    (a.out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
