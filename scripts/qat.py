"""Quantization-aware fine-tuning (QAT) of a trained detector for low-bit weights.

Post-training 4-bit weights drop YOLO26m from 0.576 to 0.196 mAP50-95 (see quantize_lowbit.py).
QAT lets the network adapt to the rounding: every forward pass during fine-tuning runs with weights
rounded to the low-bit grid, while the optimiser updates a full-precision copy (the straight-through
estimator). The rounding matches quantize_lowbit.py: symmetric, one scale per output channel,
error-minimising clip. Per-channel scales absorb the batch-norm fold, so quantizing the unfused
weights here gives the same grid as quantizing the fused weights at evaluation time.

Implementation, inside the standard Ultralytics trainer:
  on_train_batch_start  stash the full-precision weights, overwrite them with the rounded copy
  optimizer_step        put the full-precision weights back, then step (so the update and the EMA
                        apply to full precision, using gradients computed at the rounded weights)

The saved checkpoint holds full-precision weights; evaluate it with quantize_lowbit.py at the same
bit width.

    python scripts/qat.py --weights runs/target/m_bdd/weights/best.pt --data data/processed/target_yolo/data.yaml \
        --bits 4 --keep-edges --epochs 3 --name base_w4_mixed
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_lowbit import edge_layers, quantize_tensor  # noqa: E402


def build_trainer(bits: int, keep_edges: bool):
    from ultralytics.models.yolo.detect import DetectionTrainer

    class QATTrainer(DetectionTrainer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.qat_stash: dict[nn.Module, torch.Tensor] | None = None
            self.qat_bits: dict[nn.Module, int] | None = None
            self.add_callback("on_train_batch_start", QATTrainer._quantize)

        def _plan(self):
            keep = edge_layers(self.model) if keep_edges else set()
            self.qat_bits = {m: (8 if id(m) in keep else bits) for m in self.model.modules()
                             if isinstance(m, (nn.Conv2d, nn.Linear))}
            print(f"QAT: {len(self.qat_bits)} layers, {sum(b == 8 for b in self.qat_bits.values())} kept at 8 bits")

        @staticmethod
        @torch.no_grad()
        def _quantize(trainer):
            if trainer.qat_bits is None:
                trainer._plan()
            if trainer.qat_stash is not None:      # still rounded from an earlier batch in this accumulation window
                return
            trainer.qat_stash = {}
            for m, b in trainer.qat_bits.items():
                trainer.qat_stash[m] = m.weight.data.clone()
                m.weight.data.copy_(quantize_tensor(m.weight.data, b))

        @torch.no_grad()
        def _restore(self):
            if self.qat_stash:
                for m, w in self.qat_stash.items():
                    m.weight.data.copy_(w)
            self.qat_stash = None

        def optimizer_step(self):
            self._restore()
            super().optimizer_step()

    return QATTrainer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--keep-edges", action="store_true", help="first conv and head prediction layers at 8 bits")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr0", type=float, default=0.0002)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    YOLO(args.weights).train(
        trainer=build_trainer(args.bits, args.keep_edges), data=args.data, epochs=args.epochs, batch=args.batch,
        imgsz=640, optimizer="AdamW", lr0=args.lr0, lrf=0.1, warmup_epochs=0, fraction=args.fraction, workers=args.workers,
        val=False, plots=False, project=os.path.abspath("runs/qat"), name=args.name, exist_ok=True)


if __name__ == "__main__":
    main()
