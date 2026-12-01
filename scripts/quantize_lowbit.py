"""Low-bit weight quantization sweep (INT8 down to INT2) for trained Ultralytics detectors.

Simulated ("fake") quantization: every Conv2d/Linear weight is rounded to a signed b-bit grid
with one scale per output channel, then stored back as float so the normal validator can score
it. This measures the accuracy cost of b-bit weights; it does not make anything faster, because
no runtime on this machine executes 4-bit or 2-bit convolutions. Activations stay in floating
point. Batch-norm is folded into the convolutions first, as any deployment runtime would.

Per channel, the clipping range is chosen to minimise the squared rounding error (a grid search
over 20 clip ratios), which matters a lot below 8 bits. With --keep-edges the first convolution
and the detection head's final prediction layers stay at 8 bits ("mixed precision").

Examples:
    python scripts/quantize_lowbit.py --weights runs/target/m_bdd/weights/best.pt --name base \
        --data data/processed/target_yolo/data.yaml --bits 8 6 4 3 2 --mixed 4 3 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_prune_modules  # noqa: F401,E402  (classes pickled in pruned checkpoints)


def quantize_tensor(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-output-channel quantization with MSE-optimal clipping."""
    qmax = 2 ** (bits - 1) - 1                      # 2 bits -> {-1, 0, 1}
    flat = w.reshape(w.shape[0], -1).float()
    amax = flat.abs().amax(dim=1).clamp(min=1e-12)
    best_err = torch.full_like(amax, float("inf"))
    best = flat.clone()
    for ratio in torch.linspace(0.05, 1.0, 20):
        scale = (amax * ratio / qmax).unsqueeze(1)
        q = (flat / scale).round().clamp(-qmax, qmax) * scale
        err = ((q - flat) ** 2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best[better] = q[better]
    return best.reshape(w.shape).to(w.dtype)


def edge_layers(model: nn.Module) -> set[int]:
    """ids of the first conv and the head's final per-scale prediction convs."""
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    keep = {id(convs[0])}
    head = model.model[-1]
    for attr in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        for branch in getattr(head, attr, []) or []:
            last = [m for m in branch.modules() if isinstance(m, nn.Conv2d)][-1]
            keep.add(id(last))
    return keep


@torch.no_grad()
def quantize_model(model: nn.Module, bits: int, keep_edges: bool) -> dict:
    keep = edge_layers(model) if keep_edges else set()
    qbits = other = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            b = 8 if id(m) in keep else bits
            m.weight.copy_(quantize_tensor(m.weight.data, b))
            qbits += m.weight.numel() * b + m.weight.shape[0] * 16   # codes + one FP16 scale per channel
    for name, p in model.named_parameters():
        if not name.endswith("weight") or p.dim() == 1:
            other += p.numel()
    packed_mb = (qbits / 8 + other * 2) / 1e6
    return {"packed_MB": packed_mb}


def evaluate(yolo, data: str, imgsz: int, batch: int, device: str) -> dict:
    r = yolo.val(data=data, imgsz=imgsz, batch=batch, device=device, plots=False, verbose=False,
                 project="runs/lowbit", name="val", exist_ok=True)
    names = r.names
    per_class = {names[c]: float(r.box.maps[c]) for c in range(len(names))}
    return {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map), "per_class_mAP50_95": per_class}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True, help="label for this model in the output JSON")
    ap.add_argument("--data", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 6, 4, 3, 2])
    ap.add_argument("--mixed", type=int, nargs="*", default=[4, 3, 2],
                    help="bit widths to also run with first conv and head kept at 8 bits")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="results/lowbit/lowbit.json")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() else {}

    runs = [(b, False) for b in args.bits] + [(b, True) for b in args.mixed]
    for bits, mixed in runs:
        key = f"{args.name}_w{bits}" + ("_mixed" if mixed else "")
        if key in results:
            print(f"[skip] {key}")
            continue
        yolo = YOLO(args.weights)
        yolo.model.float().fuse()
        size = quantize_model(yolo.model, bits, mixed)
        metrics = evaluate(yolo, args.data, args.imgsz, args.batch, args.device)
        results[key] = {"model": args.name, "weights": args.weights, "bits": bits, "mixed": mixed,
                        **size, **metrics}
        print(f"{key}: mAP50-95 {metrics['mAP50_95']:.4f}  packed {size['packed_MB']:.2f} MB", flush=True)
        out.write_text(json.dumps(results, indent=1))

    if f"{args.name}_fp16" not in results:          # unquantized reference, same pipeline
        yolo = YOLO(args.weights)
        yolo.model.float().fuse()
        n = sum(p.numel() for p in yolo.model.parameters())
        results[f"{args.name}_fp16"] = {"model": args.name, "weights": args.weights, "bits": 16, "mixed": False,
                                        "packed_MB": n * 2 / 1e6,
                                        **evaluate(yolo, args.data, args.imgsz, args.batch, args.device)}
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
