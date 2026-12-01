"""Prune-friendly drop-in replacements for Ultralytics CSP blocks.

C2f/C3k2 and C2PSA run one 1x1 convolution and then `chunk`/`split` its output
into two halves. Dependency-graph pruners cannot keep channel indices consistent
across that split, so pruning crashes or produces wrong shapes. These subclasses
hold the two halves as two separate convolutions (`cv1a`, `cv1b`) whose weights
are exact slices of the original `cv1`: outputs are numerically identical before
pruning, and each half can then be pruned independently.

Pruned checkpoints pickle these classes, so keep this file importable (the
project's scripts add `scripts/` to `sys.path` via `import yolo_prune_modules`).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from ultralytics.nn.modules.block import C2f, C2PSA


def _slice_conv(conv: nn.Module, start: int, end: int) -> nn.Module:
    """Copy of an Ultralytics Conv (conv + bn + act) keeping output channels [start, end)."""
    new = copy.deepcopy(conv)
    c = end - start
    new.conv.weight = nn.Parameter(conv.conv.weight.data[start:end].clone())
    if conv.conv.bias is not None:
        new.conv.bias = nn.Parameter(conv.conv.bias.data[start:end].clone())
    new.conv.out_channels = c
    bn = getattr(conv, "bn", None)
    if isinstance(bn, nn.BatchNorm2d):
        nb = new.bn
        nb.weight = nn.Parameter(bn.weight.data[start:end].clone())
        nb.bias = nn.Parameter(bn.bias.data[start:end].clone())
        nb.running_mean = bn.running_mean.data[start:end].clone()
        nb.running_var = bn.running_var.data[start:end].clone()
        nb.num_features = c
    return new


class C2fSplit(C2f):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1a(x), self.cv1b(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    forward_split = forward


class C2PSASplit(C2PSA):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv2(torch.cat((self.cv1a(x), self.m(self.cv1b(x))), 1))


def make_prunable(model: nn.Module) -> int:
    """Convert every C2f-family and C2PSA block in place. Returns the number converted."""
    n = 0
    for m in model.modules():
        if isinstance(m, (C2fSplit, C2PSASplit)):
            continue
        if isinstance(m, (C2f, C2PSA)):
            c = m.c
            m.cv1a = _slice_conv(m.cv1, 0, c)
            m.cv1b = _slice_conv(m.cv1, c, 2 * c)
            del m.cv1
            m.__class__ = C2fSplit if isinstance(m, C2f) else C2PSASplit
            n += 1
    return n
