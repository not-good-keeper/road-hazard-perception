"""Prune a trained Ultralytics detector, then fine-tune to recover accuracy.

Two methods:

structured   Removes whole convolution channels with Torch-Pruning's dependency
             graph (L2 group-norm importance). The network really gets smaller,
             so parameters, FLOPs, file size and latency all drop. The detection
             head's output layers and attention blocks are excluded so class/box
             outputs and attention head dimensions stay valid.

unstructured Zeros the smallest-magnitude individual weights globally (conv
             layers only). Shapes are unchanged, so dense hardware does not run
             faster, but the zeros compress well (see gzip size in benchmark.py).
             During fine-tuning the mask is re-applied after every optimizer step.

Examples:
    python scripts/prune.py structured --weights best.pt --data target.yaml --ratio 0.3 --epochs 10
    python scripts/prune.py unstructured --weights best.pt --data target.yaml --sparsity 0.5 --epochs 5
    python scripts/prune.py sweep --weights best.pt --data target.yaml   # no fine-tune, sensitivity curve
"""

from __future__ import annotations

import argparse
import os
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

import yolo_prune_modules  # noqa: F401  (pickled classes of pruned checkpoints)


# --------------------------------------------------------------------------- helpers
def load_float_model(weights: str):
    from ultralytics import YOLO
    yolo = YOLO(weights)
    model = yolo.model.float()
    for p in model.parameters():
        p.requires_grad_(True)
    return yolo, model


def count(model: nn.Module, imgsz: int = 640) -> dict:
    import torch_pruning as tp
    model = copy.deepcopy(model).eval()
    x = torch.zeros(1, 3, imgsz, imgsz, device=next(model.parameters()).device)
    macs, params = tp.utils.count_ops_and_params(model, x)
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    return {"params_M": params / 1e6, "gflops": 2 * macs / 1e9, "nonzero_params_M": nonzero / 1e6}


def finetune(yolo_weights: str, model: nn.Module, data: str, epochs: int, imgsz: int, name: str,
             project: str, batch: int, masks: dict | None = None, lr0: float | None = None,
             fraction: float = 1.0, workers: int = 8):
    """Fine-tune an already-modified model object with the standard Ultralytics trainer."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class ModifiedModelTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model.criterion = None
            for p in model.parameters():
                p.requires_grad_(True)
            return model

    yolo = YOLO(yolo_weights)
    if masks:
        def reapply(trainer):
            with torch.no_grad():
                targets = [trainer.model]
                if getattr(trainer, "ema", None) is not None:
                    targets.append(trainer.ema.ema)
                for target in targets:
                    params = dict(target.named_parameters())
                    for k, m in masks.items():
                        if k in params:
                            params[k].mul_(m.to(params[k].device, params[k].dtype))
        yolo.add_callback("on_train_batch_end", reapply)
        yolo.add_callback("on_train_epoch_end", reapply)
    extra = {} if lr0 is None else {"lr0": lr0, "optimizer": "SGD"}
    yolo.train(trainer=ModifiedModelTrainer, data=data, epochs=epochs, imgsz=imgsz, batch=batch,
               device=0, workers=workers, amp=True, fraction=fraction, close_mosaic=max(1, epochs // 3), warmup_epochs=0.5,
               project=project, name=name, exist_ok=True, plots=True, seed=42, **extra)
    return Path(project) / name / "weights" / "best.pt"


def evaluate(weights: str, data: str, imgsz: int, name: str, project: str) -> dict:
    from ultralytics import YOLO
    m = YOLO(weights).val(data=data, imgsz=imgsz, batch=8, device=0, plots=False, verbose=False, workers=4,
                          project=project, name=name, exist_ok=True)
    return {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}


def save_like_ultralytics(model: nn.Module, src_weights: str, dst: Path) -> None:
    ckpt = torch.load(src_weights, map_location="cpu", weights_only=False)
    ckpt.update({"model": copy.deepcopy(model).half(), "ema": None, "optimizer": None,
                 "epoch": -1, "train_args": ckpt.get("train_args", {})})
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)


# --------------------------------------------------------------------------- structured
def structured_prune(model: nn.Module, ratio: float, imgsz: int, steps: int = 4) -> nn.Module:
    import torch_pruning as tp

    from yolo_prune_modules import make_prunable

    model = model.cpu().eval()
    x = torch.randn(1, 3, imgsz, imgsz)
    with torch.no_grad():
        ref = model(x)
        converted = make_prunable(model)
        new = model(x)
    ref = ref[0] if isinstance(ref, (list, tuple)) else ref
    new = new[0] if isinstance(new, (list, tuple)) else new
    print("split {} CSP blocks; max output change {:.2e}".format(converted, (ref - new).abs().max().item()))
    head = model.model[-1]
    ignored = [head]
    for m in model.modules():
        if "Attention" in type(m).__name__ or "PSA" in type(m).__name__:
            ignored.append(m)
    example = torch.randn(1, 3, imgsz, imgsz)

    def output_transform(out):
        # Trace through raw head tensors rather than post-processed top-k results.
        if isinstance(out, (list, tuple)):
            return [o for o in out if isinstance(o, torch.Tensor)] or out
        if isinstance(out, dict):
            return [v for v in out.values() if isinstance(v, torch.Tensor)]
        return out

    pruner = tp.pruner.MetaPruner(
        model, example,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        pruning_ratio=ratio,
        iterative_steps=steps,
        ignored_layers=ignored,
        round_to=8,
        output_transform=output_transform,
    )
    for i in range(steps):
        pruner.step()
        with torch.no_grad():
            model(example)  # shape check after every step
        print("structured step {}/{} ok".format(i + 1, steps))
    return model


# --------------------------------------------------------------------------- unstructured
def magnitude_masks(model: nn.Module, sparsity: float) -> dict:
    head = model.model[-1]
    head_out = set()
    for seq_name in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        seq = getattr(head, seq_name, None)
        if seq is None:
            continue
        for branch in seq:
            last = [m for m in branch.modules() if isinstance(m, nn.Conv2d)][-1]
            head_out.add(id(last.weight))
    first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    names, tensors = [], []
    for name, p in model.named_parameters():
        if p.dim() == 4 and id(p) not in head_out and p is not first_conv.weight:
            names.append(name)
            tensors.append(p.detach().abs().flatten().float())
    allw = torch.cat(tensors)
    k = int(sparsity * allw.numel())
    threshold = allw.kthvalue(k).values if k > 0 else allw.min() - 1
    params = dict(model.named_parameters())
    masks = {n: (params[n].detach().abs() > threshold).float() for n in names}
    with torch.no_grad():
        for n, m in masks.items():
            params[n].mul_(m)
    return masks


# --------------------------------------------------------------------------- CLI
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("structured", "unstructured", "sweep"))
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--ratio", type=float, default=0.3, help="structured: channel pruning ratio")
    p.add_argument("--sparsity", type=float, default=0.5, help="unstructured: fraction of conv weights zeroed")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--fraction", type=float, default=1.0, help="Fraction of training images (quick tests)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--project", default="runs/prune")
    p.add_argument("--name", default=None)
    a = p.parse_args()
    project = os.path.abspath(a.project)  # Path.resolve() can stay relative on py3.9/Windows

    if a.mode == "sweep":
        rows = []
        for s in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            _, model = load_float_model(a.weights)
            magnitude_masks(model, s) if s > 0 else None
            out = Path(project) / "sweep" / "sparsity_{:.1f}.pt".format(s)
            save_like_ultralytics(model, a.weights, out)
            r = {"sparsity": s, **evaluate(str(out), a.data, a.imgsz, "sweep_{:.1f}".format(s), project)}
            rows.append(r)
            print(r)
        for ratio in (0.1, 0.2, 0.3, 0.4, 0.5):
            _, model = load_float_model(a.weights)
            model = structured_prune(model, ratio, a.imgsz)
            out = Path(project) / "sweep" / "structured_{:.1f}.pt".format(ratio)
            save_like_ultralytics(model, a.weights, out)
            r = {"structured_ratio": ratio, **count(model, a.imgsz),
                 **evaluate(str(out), a.data, a.imgsz, "sweep_struct_{:.1f}".format(ratio), project)}
            rows.append(r)
            print(r)
        (Path(project) / "sweep" / "sweep.json").write_text(json.dumps(rows, indent=2))
        return

    _, model = load_float_model(a.weights)
    before = count(model, a.imgsz)
    if a.mode == "structured":
        name = a.name or "structured_{:.2f}".format(a.ratio)
        model = structured_prune(model, a.ratio, a.imgsz)
        masks = None
    else:
        name = a.name or "unstructured_{:.2f}".format(a.sparsity)
        masks = magnitude_masks(model, a.sparsity)
    after = count(model, a.imgsz)
    print("before:", before, "\nafter: ", after)
    pruned_path = Path(project) / name / "pruned_no_finetune.pt"
    save_like_ultralytics(model, a.weights, pruned_path)
    no_ft = evaluate(str(pruned_path), a.data, a.imgsz, name + "_noft", project)
    print("accuracy right after pruning:", no_ft)

    best = finetune(a.weights, model.cuda(), a.data, a.epochs, a.imgsz, name, project, a.batch,
                    masks=masks, lr0=a.lr0, fraction=a.fraction, workers=a.workers)
    ft = evaluate(str(best), a.data, a.imgsz, name + "_ft", project)
    summary = {"mode": a.mode, "ratio": a.ratio if a.mode == "structured" else None,
               "sparsity": a.sparsity if a.mode == "unstructured" else None,
               "before": before, "after": after, "no_finetune": no_ft, "finetuned": ft,
               "finetuned_weights": str(best)}
    (Path(project) / name / "prune_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
