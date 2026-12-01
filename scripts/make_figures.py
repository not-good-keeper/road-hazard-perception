"""Draw the README figures from the result files.

    results/figures/pruning.png        sensitivity sweep and fine-tuning recovery
    results/figures/cpu_frontier.png   CPU latency against mAP50-95 for each export
    results/figures/lowbit.png         mAP50-95 against weight bit width (if the low-bit sweep has run)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
ORANGE, YELLOW, RED, INK, GREY = "#E0620F", "#C99A0B", "#D0313F", "#16191D", "#8A8F98"

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": "#E6E3DC", "grid.linewidth": 0.8, "figure.dpi": 150,
})


def load(path: str):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def column(path: str, name: str) -> list[float]:
    with open(ROOT / path, newline="") as f:
        rows = list(csv.DictReader(f))
    key = next(k for k in rows[0] if k.strip() == name)
    return [float(r[key]) for r in rows]


def pruning():
    sweep = load("runs/prune/sweep/sweep.json")
    unstr = [(d["sparsity"], d["mAP50_95"]) for d in sweep if "sparsity" in d]
    struct = [(0.0, unstr[0][1])] + [(d["structured_ratio"], d["mAP50_95"]) for d in sweep if "structured_ratio" in d]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot([x * 100 for x, _ in unstr], [y for _, y in unstr], "o-", color=ORANGE, label="Weights zeroed (unstructured)")
    a.plot([x * 100 for x, _ in struct], [y for _, y in struct], "s-", color=INK, label="Channels removed (structured)")
    a.set(xlabel="Share pruned (%)", ylabel="mAP50-95", title="Before fine-tuning", ylim=(-0.02, 0.62))
    a.legend(frameon=False, loc="center left", bbox_to_anchor=(0.12, 0.42))

    for run, label, color in [("structured_0.30", "30% channels removed", INK),
                              ("structured_0.50", "50% channels removed", GREY),
                              ("unstructured_0.50", "50% weights zeroed", ORANGE)]:
        y = column(f"runs/prune/{run}/results.csv", "metrics/mAP50-95(B)")
        b.plot(range(1, len(y) + 1), y, "o-", ms=3, color=color, label=label)
    b.axhline(0.576, color=RED, ls="--", lw=1)
    b.text(15, 0.579, "unpruned 0.576", color=RED, ha="right", va="bottom", fontsize=9)
    b.set(xlabel="Fine-tuning epoch", ylabel="mAP50-95", title="Recovery during fine-tuning", ylim=(0.34, 0.6))
    b.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "pruning.png")
    plt.close(fig)


OFFSETS = {"base_pt_cpu": (-8, 2, "right"), "base_openvino_fp32_cpu": (0, -30, "center"),
           "base_onnx_fp32_cpu": (8, 2, "left")}


def cpu_frontier():
    bench = load("results/benchmark/benchmark.json")
    show = [("base_pt_cpu", "YOLO26m PyTorch FP32"), ("base_onnx_fp32_cpu", "ONNX Runtime FP32"),
            ("base_openvino_fp32_cpu", "OpenVINO FP32"), ("base_onnx_int8_cpu", "ONNX Runtime INT8"),
            ("base_openvino_int8_cpu", "OpenVINO INT8"), ("pruned30_openvino_int8_cpu", "30% pruned + OpenVINO INT8"),
            ("nano_openvino_int8_cpu", "YOLO26n OpenVINO INT8"), ("nano_kd_openvino_int8_cpu", "YOLO26n distilled INT8")]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    pts = []
    for key, label in show:
        r = bench.get(key)
        if not r or r.get("latency_inference_ms") is None:
            continue
        x, y = r["latency_inference_ms"], r["mAP50_95"]
        pts.append((x, y))
        hl = "INT8" in label and "ONNX" not in label and "distilled" not in label
        ax.scatter(x, y, s=70 if hl else 40, color=ORANGE if hl else GREY, zorder=3)
        dx, dy, ha = OFFSETS.get(key, (7, -4, "left"))
        ax.annotate(f"{label}\n{x:.0f} ms, {y:.3f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.5, color=INK, ha=ha)
    front, best = [], -1.0
    for x, y in sorted(pts):
        if y > best:
            front.append((x, y))
            best = y
    ax.plot(*zip(*front), "--", color=ORANGE, lw=1.4, zorder=2)
    ax.set_xscale("log")
    ax.set(xlabel="CPU inference per image, ms (log scale, Ryzen 5 5500, batch 1)", ylabel="mAP50-95",
           title="Every CPU export, with the speed-accuracy frontier dashed", xlim=(7, 900), ylim=(0.47, 0.585))
    fig.tight_layout()
    fig.savefig(OUT / "cpu_frontier.png")
    plt.close(fig)


def lowbit():
    data = load("results/lowbit/lowbit.json")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(10.5, 4))
    names = {"base": ("YOLO26m", ORANGE), "pruned30": ("YOLO26m, 30% pruned", INK), "nano": ("YOLO26n", GREY)}
    for model, (label, color) in names.items():
        for mixed, style in [(False, "o-"), (True, "s--")]:
            pts = sorted((r["bits"], r["mAP50_95"]) for r in data.values()
                         if r["model"] == model and (r["mixed"] == mixed or r["bits"] == 16 or (mixed and r["bits"] == 8)))
            if len(pts) < 2:
                continue
            ax.plot([b for b, _ in pts], [m for _, m in pts], style, color=color, ms=5,
                    label=label + (", first conv and head at 8 bits" if mixed else ""))
    qat = data.get("qat_w4_mixed")
    if qat:
        ax.scatter([4], [qat["mAP50_95"]], marker="*", s=220, color=RED, zorder=4,
                   label="YOLO26m, first conv and head at 8 bits,\nafter quantization-aware training")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 3, 4, 6, 8, 16])
    ax.set_xticklabels(["2", "3", "4", "6", "8", "16"])
    ax.invert_xaxis()
    ax.set(xlabel="Weight bits (activations stay in floating point)", ylabel="mAP50-95",
           title="Weight quantization: post-training lines, quantization-aware training star", ylim=(-0.02, 0.62))
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(OUT / "lowbit.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pruning()
    cpu_frontier()
    lowbit()
    print("figures written to", OUT)
