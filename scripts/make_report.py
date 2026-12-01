"""Assemble every result in the project into one self-contained HTML report.

Reads run outputs (results.csv, prune summaries, benchmark JSON, distance demo)
and writes results/report.html with inline SVG charts and embedded images.
Sections whose inputs do not exist yet render as "pending" instead of failing,
so the report can be rebuilt at any point while the pipeline runs.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "report.html"
sys.path.insert(0, str(ROOT / "scripts"))

RUN_LABELS = {
    "m_coco": "COCO → target",
    "m_bdd": "COCO → BDD100K → target",
    "m_freeze10": "COCO → target, backbone frozen",
    "m_scratch": "No pretraining (random init)",
    "n_coco": "YOLO26n, COCO → target",
    "n_kd": "YOLO26n distilled from YOLO26m",
    "l_coco": "YOLO26l, COCO → target (time-budgeted)",
}


# ----------------------------------------------------------------------------- data
def jload(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def run_dir(group: str, name: str) -> Path | None:
    for base in (ROOT / "runs" / group, ROOT / "runs" / "detect" / "runs" / group):
        if (base / name / "results.csv").exists():
            return base / name
    return None


def results_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k.strip(): float(v) for k, v in r.items() if v.strip()})
    return rows


def img_data_uri(path: Path, width: int = 960, quality: int = 78) -> str | None:
    try:
        import cv2
        im = cv2.imread(str(path))
        if im is None:
            return None
        if im.shape[1] > width:
            im = cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None
    except Exception:
        return None


def fmt(v, digits=3, suffix=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, (int, float)):
        return "{:,.{}f}{}".format(v, digits, suffix)
    return html.escape(str(v))


def esc(s) -> str:
    return html.escape(str(s))


def pending(msg: str) -> str:
    return '<p class="pending">Pending: {}</p>'.format(esc(msg))


# ----------------------------------------------------------------------------- SVG charts
def nice_max(v: float) -> float:
    if v <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * exp >= v:
            return m * exp
    return 10 * exp


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def line_chart(series, x_label, y_label, y_max=None, x_max=None, height=300, y_fmt="{:.2f}"):
    """series: list of (label, xs, ys, colour_index, dashed)."""
    W, H, L, R, T, B = 680, height, 56, 16, 14, 44
    xs_all = [x for s in series for x in s[1]] or [1]
    ys_all = [y for s in series for y in s[2]] or [1]
    xmax = x_max or max(xs_all)
    xmin = min(xs_all + [0])
    ymax = y_max or nice_max(max(ys_all))
    sx = lambda x: L + (x - xmin) / ((xmax - xmin) or 1) * (W - L - R)
    sy = lambda y: T + (1 - y / ymax) * (H - T - B)
    parts = ['<svg class="chart" viewBox="0 0 {} {}" role="img" aria-label="{}">'.format(W, H, esc(y_label))]
    for t in ticks(0, ymax):
        parts.append('<line class="grid" x1="{}" x2="{}" y1="{:.1f}" y2="{:.1f}"/>'.format(L, W - R, sy(t), sy(t)))
        parts.append('<text class="tick" x="{}" y="{:.1f}" text-anchor="end">{}</text>'.format(L - 8, sy(t) + 4, y_fmt.format(t)))
    for t in ticks(xmin, xmax, 5):
        parts.append('<text class="tick" x="{:.1f}" y="{}" text-anchor="middle">{}</text>'.format(
            sx(t), H - B + 18, ("{:.0f}" if xmax > 5 else "{:.1f}").format(t)))
    parts.append('<line class="axis" x1="{}" x2="{}" y1="{}" y2="{}"/>'.format(L, W - R, H - B, H - B))
    parts.append('<text class="axlabel" x="{}" y="{}" text-anchor="middle">{}</text>'.format((L + W - R) / 2, H - 6, esc(x_label)))
    parts.append('<text class="axlabel" transform="translate(14 {}) rotate(-90)" text-anchor="middle">{}</text>'.format(
        (T + H - B) / 2, esc(y_label)))
    for label, xs, ys, ci, dashed in series:
        if not xs:
            continue
        pts = " ".join("{:.1f},{:.1f}".format(sx(x), sy(y)) for x, y in zip(xs, ys))
        parts.append('<polyline class="ln c{}{}" points="{}"><title>{}</title></polyline>'.format(
            ci, " dash" if dashed else "", pts, esc(label)))
        parts.append('<circle class="pt c{}" cx="{:.1f}" cy="{:.1f}" r="3.5"/>'.format(ci, sx(xs[-1]), sy(ys[-1])))
    parts.append("</svg>")
    legend = "".join('<span class="key"><i class="sw c{}{}"></i>{}</span>'.format(ci, " dash" if d else "", esc(l))
                     for l, xs, _, ci, d in series if xs)
    return '<figure class="fig">{}<figcaption class="legend">{}</figcaption></figure>'.format("".join(parts), legend)


def scatter(points, x_label, y_label, height=320):
    """points: list of (index, label, x, y, colour_index). Log-scaled x (latency)."""
    if not points:
        return ""
    W, H, L, R, T, B = 680, height, 56, 20, 16, 44
    xs = [p[2] for p in points]
    ys = [p[3] for p in points]
    lx0, lx1 = math.log10(min(xs) * 0.8), math.log10(max(xs) * 1.25)
    y0 = max(0.0, math.floor((min(ys) - 0.05) * 20) / 20)
    y1 = min(1.0, math.ceil((max(ys) + 0.02) * 20) / 20)
    sx = lambda x: L + (math.log10(x) - lx0) / (lx1 - lx0) * (W - L - R)
    sy = lambda y: T + (1 - (y - y0) / ((y1 - y0) or 1)) * (H - T - B)
    parts = ['<svg class="chart" viewBox="0 0 {} {}" role="img" aria-label="accuracy versus latency">'.format(W, H)]
    for t in ticks(y0, y1, 4):
        parts.append('<line class="grid" x1="{}" x2="{}" y1="{:.1f}" y2="{:.1f}"/>'.format(L, W - R, sy(t), sy(t)))
        parts.append('<text class="tick" x="{}" y="{:.1f}" text-anchor="end">{:.2f}</text>'.format(L - 8, sy(t) + 4, t))
    for d in range(int(math.floor(lx0)), int(math.ceil(lx1)) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** d
            if lx0 <= math.log10(v) <= lx1:
                parts.append('<line class="grid" x1="{0:.1f}" x2="{0:.1f}" y1="{1}" y2="{2}"/>'.format(sx(v), T, H - B))
                parts.append('<text class="tick" x="{:.1f}" y="{}" text-anchor="middle">{:g}</text>'.format(sx(v), H - B + 18, v))
    parts.append('<text class="axlabel" x="{}" y="{}" text-anchor="middle">{}</text>'.format((L + W - R) / 2, H - 6, esc(x_label)))
    parts.append('<text class="axlabel" transform="translate(14 {}) rotate(-90)" text-anchor="middle">{}</text>'.format(
        (T + H - B) / 2, esc(y_label)))
    for idx, label, x, y, ci in points:
        parts.append('<g class="dot"><circle class="pt c{}" cx="{:.1f}" cy="{:.1f}" r="11"/>'
                     '<text class="dotnum" x="{:.1f}" y="{:.1f}" text-anchor="middle">{}</text>'
                     '<title>{}: {:.1f} ms, mAP50-95 {:.3f}</title></g>'.format(
                         ci, sx(x), sy(y), sx(x), sy(y) + 4, idx, esc(label), x, y))
    parts.append("</svg>")
    return '<figure class="fig">{}</figure>'.format("".join(parts))


def hbars(rows, unit, digits=1, max_v=None):
    """rows: (label, value, colour_index). Rendered as HTML so labels wrap on phones."""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return ""
    mv = max_v or max(r[1] for r in rows)
    out = ['<div class="bars">']
    for label, v, ci in rows:
        out.append('<div class="bar"><span class="bl">{}</span><span class="bt"><i class="c{}" style="width:{:.1f}%"></i></span>'
                   '<span class="bv">{} {}</span></div>'.format(esc(label), ci, 100 * v / mv, fmt(v, digits), unit))
    out.append("</div>")
    return "".join(out)


# ----------------------------------------------------------------------------- sections
def section_data() -> str:
    tgt = jload(ROOT / "data/processed/target_yolo/preparation_report.json") or {}
    pl = jload(ROOT / "data/processed/target_yolo/pseudo_labels.json") or {}
    bdd = jload(ROOT / "data/processed/bdd100k_yolo/preparation_report.json") or {}
    cam = jload(ROOT / "data/processed/bdd100k_camera_metadata.json") or {}
    g = lambda k: tgt.get(k, 0)
    rows = [
        ("Traffic cone", "nuImages <code>movable_object.trafficcone</code>", g("train/traffic_cone"), g("val/traffic_cone")),
        ("Barrier", "nuImages <code>movable_object.barrier</code>", g("train/barrier"), g("val/barrier")),
        ("Stop sign", "COCO 2017 <code>stop sign</code> (human labels)", g("train/stop_sign"), g("val/stop_sign")),
        ("Stop sign", "YOLO26l teacher on nuImages, conf ≥ {} (pseudo-labels)".format(pl.get("conf", 0.7)),
         pl.get("train_added", 0), pl.get("val_added", 0)),
    ]
    table = "".join("<tr><td>{}</td><td>{}</td><td class='n'>{:,}</td><td class='n'>{:,}</td></tr>".format(*r) for r in rows)
    n_tr = g("train/nuimages_images") + g("train/coco_images")
    n_va = g("val/nuimages_images") + g("val/coco_images")
    bdd_boxes = sum((bdd.get("train", {}).get("boxes_by_class") or {}).values())
    grid = img_data_uri(ROOT / "results/figures/pseudo_label_stop_signs_sample.jpg", width=1280, quality=80)
    intr = (cam.get("coverage") or {}).get("intrinsics_present", 0)
    return """
<section id="data"><div class="wrap">
<p class="eyebrow">Datasets</p>
<h2>Three sources, one three-class detector</h2>
<p class="lede">BDD100K has no cone, barrier or stop-sign label (only a broad <em>traffic sign</em>), so it serves as a
road-domain pretraining stage. The target classes come from human-labelled nuImages front-camera frames and COCO.</p>
<div class="split">
  <div class="tablewrap"><table>
    <thead><tr><th>Class</th><th>Source</th><th class="n">Train boxes</th><th class="n">Val boxes</th></tr></thead>
    <tbody>{table}</tbody>
    <tfoot><tr><td colspan="2">Images ({neg:,} nuImages train frames contain none of the classes and stay as negatives)</td>
      <td class="n">{n_tr:,}</td><td class="n">{n_va:,}</td></tr></tfoot>
  </table></div>
  <dl class="facts">
    <div><dt>BDD100K stage</dt><dd>{bdd_img:,} train images, {bdd_boxes:,} boxes, 10 road classes (20k-image subset used for adaptation)</dd></div>
    <div><dt>Camera intrinsics in BDD100K labels</dt><dd>{intr:,} of {cam_n:,} files</dd></div>
    <div><dt>Licences</dt><dd>nuImages CC BY-NC-SA 4.0 · COCO CC BY 4.0 · BDD100K BSD-3 terms</dd></div>
  </dl>
</div>
<h3>Pseudo-label audit</h3>
<p>nuImages never annotates stop signs, so every real stop sign in those frames would be trained as background. A
COCO-pretrained YOLO26l labelled them. A random sample at confidence ≥ 0.5 included Singapore no-entry signs and sign
backs, so the threshold was raised to 0.7 ({kept} kept of {allb}). The sample below is from the 0.5 pass and shows why.</p>
{grid}
</div></section>""".format(
        table=table, neg=g("train/nuimages_negatives"), n_tr=n_tr, n_va=n_va,
        bdd_img=(bdd.get("train") or {}).get("images", 0), bdd_boxes=bdd_boxes, intr=intr,
        cam_n=cam.get("annotation_files_scanned", 0), kept=len(pl.get("boxes", [])), allb=pl.get("boxes_all_conf_0.5", "–"),
        grid='<img class="wide" alt="Grid of 40 pseudo-labelled stop-sign crops with confidences" src="{}">'.format(grid) if grid else "")


def section_transfer(tl_bench: dict) -> tuple[str, dict]:
    series, rows, best = [], [], {}
    for i, name in enumerate(RUN_LABELS):
        d = run_dir("target", name)
        if not d:
            continue
        r = results_csv(d / "results.csv")
        if not r:
            continue
        xs = [x["epoch"] for x in r]
        ys = [x["metrics/mAP50-95(B)"] for x in r]
        series.append((RUN_LABELS[name], xs, ys, i, name == "m_scratch"))
        b = tl_bench.get("tl_" + name, {})
        best[name] = max(ys)
        per_class = " · ".join("{} {:.3f}".format(k.replace("_", " "), v)
                               for k, v in (b.get("per_class_mAP50_95") or {}).items()) or "–"
        rows.append("<tr><td>{}</td><td class='n'>{}</td><td class='n'>{}</td><td class='n'>{}</td><td>{}</td></tr>".format(
            esc(RUN_LABELS[name]), len(r), fmt(b.get("mAP50", max(x["metrics/mAP50(B)"] for x in r))),
            fmt(b.get("mAP50_95", max(ys))), per_class))
    bdd = run_dir("bdd", "m")
    bdd_note = ""
    if bdd:
        r = results_csv(bdd / "results.csv")
        if r:
            bdd_note = ("<p>BDD100K adaptation stage (YOLO26m, 10 road classes, {} epochs on 20k images): best mAP50 {:.3f}, "
                        "mAP50-95 {:.3f} on a 2,500-image val subset.</p>").format(
                len(r), max(x["metrics/mAP50(B)"] for x in r), max(x["metrics/mAP50-95(B)"] for x in r))
    chart = line_chart(series, "epoch", "val mAP50-95") if series else pending("training runs")
    return """
<section id="transfer"><div class="wrap">
<p class="eyebrow">Model training &amp; transfer learning</p>
<h2>What pretraining buys</h2>
<p class="lede">Same data, same 640&nbsp;px input, same epoch budget; only the starting weights and the frozen layers change.</p>
{chart}
{bdd_note}
<div class="tablewrap"><table>
<thead><tr><th>Strategy</th><th class="n">Epochs</th><th class="n">mAP50</th><th class="n">mAP50-95</th><th>Per-class mAP50-95</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</div></section>""".format(chart=chart, bdd_note=bdd_note, rows="".join(rows) or "<tr><td colspan=5>pending</td></tr>"), best


def section_pruning() -> str:
    sweep = jload(ROOT / "runs/prune/sweep/sweep.json")
    base = None
    if sweep:
        un = [r for r in sweep if "sparsity" in r]
        st = [r for r in sweep if "structured_ratio" in r]
        base = next((r["mAP50_95"] for r in un if r["sparsity"] == 0), None)
        series = [("Unstructured: zero smallest weights", [r["sparsity"] for r in un], [r["mAP50_95"] for r in un], 1, False),
                  ("Structured: remove channels", [0.0] + [r["structured_ratio"] for r in st],
                   ([base] if base is not None else [un[0]["mAP50_95"]]) + [r["mAP50_95"] for r in st], 0, False)]
        chart = line_chart(series, "fraction removed (before any fine-tuning)", "val mAP50-95", x_max=0.8)
    else:
        chart = pending("pruning sensitivity sweep")
    rows = []
    for name, label in (("structured_0.30", "Structured, 30% channels"), ("structured_0.50", "Structured, 50% channels"),
                        ("unstructured_0.50", "Unstructured, 50% weights")):
        s = jload(ROOT / "runs/prune" / name / "prune_summary.json")
        if not s:
            rows.append("<tr><td>{}</td><td colspan=6 class='pending'>pending</td></tr>".format(label))
            continue
        b, a = s["before"], s["after"]
        rows.append("<tr><td>{}</td><td class='n'>{:.1f} → {:.1f}</td><td class='n'>{:.1f} → {:.1f}</td>"
                    "<td class='n'>{:.1f} → {:.1f}</td><td class='n'>{:.3f}</td><td class='n'><b>{:.3f}</b></td>"
                    "<td class='n'>{}</td></tr>".format(
                        label, b["params_M"], a["params_M"], b["nonzero_params_M"], a["nonzero_params_M"],
                        b["gflops"], a["gflops"], s["no_finetune"]["mAP50_95"], s["finetuned"]["mAP50_95"],
                        "{:.0f}%".format(100 * s["finetuned"]["mAP50_95"] / base) if base else "–"))
    return """
<section id="pruning"><div class="wrap">
<p class="eyebrow">Pruning</p>
<h2>Cut first, then retrain</h2>
<p class="lede">Structured pruning removes whole convolution channels (dependency-graph aware, L2 group importance),
so the network gets physically smaller and faster. Unstructured pruning zeroes individual weights; shapes stay the same,
so dense GPUs gain nothing, but the zeros compress. The sweep shows accuracy right after cutting; the table shows recovery
after fine-tuning.</p>
{chart}
<div class="tablewrap"><table>
<thead><tr><th>Method</th><th class="n">Params (M)</th><th class="n">Non-zero (M)</th><th class="n">GFLOPs @640</th>
<th class="n">mAP50-95 after cut</th><th class="n">after fine-tune</th><th class="n">of dense</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="note">CSP blocks (C3k2, C2PSA) split one 1×1 convolution with <code>chunk()</code>, which breaks channel tracking.
Each was rewritten as two equivalent convolutions before pruning (max output change 8.5e-4); the detection head and
attention blocks are excluded so box outputs and attention head sizes stay valid.</p>
</div></section>""".format(chart=chart, rows="".join(rows))


def section_distill(best_tl: dict, tl_bench: dict) -> str:
    rows = []
    for name, params in (("m_coco" if not (ROOT / "runs/target/deployment_candidate.txt").exists()
                          else (ROOT / "runs/target/deployment_candidate.txt").read_text().strip(), 21.9),
                         ("n_coco", 2.5), ("n_kd", 2.5)):
        b = tl_bench.get("tl_" + name, {})
        score = b.get("mAP50_95", best_tl.get(name))
        role = {"n_coco": "Student, trained alone", "n_kd": "Student, distilled"}.get(name, "Teacher (YOLO26m)")
        rows.append((role, params, b.get("mAP50"), score))
    if not any(r[3] for r in rows[1:]):
        body = pending("YOLO26n runs with and without distillation")
    else:
        body = '<div class="tablewrap"><table><thead><tr><th>Model</th><th class="n">Params (M)</th><th class="n">mAP50</th>' \
               '<th class="n">mAP50-95</th></tr></thead><tbody>{}</tbody></table></div>'.format("".join(
                   "<tr><td>{}</td><td class='n'>{:.1f}</td><td class='n'>{}</td><td class='n'>{}</td></tr>".format(
                       esc(r[0]), r[1], fmt(r[2]), fmt(r[3])) for r in rows))
    return """
<section id="distill"><div class="wrap">
<p class="eyebrow">Knowledge distillation</p>
<h2>A small model taught by a big one</h2>
<p class="lede">The 2.5M-parameter YOLO26n trains twice with the same data and schedule: once on labels alone, once with
the 21.8M-parameter YOLO26m detector as teacher. During distillation, learned 1×1 projectors align the student's neck
features to the teacher's, and a score-weighted L2 loss (weight 6) pulls them together alongside the detection loss.</p>
{body}
</div></section>""".format(body=body)


VARIANT_LABELS = {
    "base_pt_fp16": ("Dense, PyTorch FP16", "GPU"), "base_trt_fp16": ("Dense, TensorRT FP16", "GPU"),
    "base_trt_int8": ("Dense, TensorRT INT8", "GPU"), "pruned30_pt_fp16": ("Pruned 30%, PyTorch FP16", "GPU"),
    "pruned30_trt_fp16": ("Pruned 30%, TensorRT FP16", "GPU"), "pruned30_trt_int8": ("Pruned 30%, TensorRT INT8", "GPU"),
    "pruned50_pt_fp16": ("Pruned 50%, PyTorch FP16", "GPU"), "sparse50_pt_fp16": ("50% sparse, PyTorch FP16", "GPU"),
    "nano_pt_fp16": ("YOLO26n, PyTorch FP16", "GPU"), "nano_trt_int8": ("YOLO26n, TensorRT INT8", "GPU"),
    "nano_kd_pt_fp16": ("YOLO26n distilled, PyTorch FP16", "GPU"),
    "nano_kd_trt_int8": ("YOLO26n distilled, TensorRT INT8", "GPU"),
    "nano_kd_openvino_int8_cpu": ("YOLO26n distilled, OpenVINO INT8", "CPU"),
    "base_pt_cpu": ("Dense, PyTorch FP32", "CPU"), "base_onnx_fp32_cpu": ("Dense, ONNX Runtime FP32", "CPU"),
    "base_onnx_int8_cpu": ("Dense, ONNX Runtime INT8", "CPU"), "base_openvino_fp32_cpu": ("Dense, OpenVINO FP32", "CPU"),
    "base_openvino_int8_cpu": ("Dense, OpenVINO INT8", "CPU"),
    "pruned30_openvino_int8_cpu": ("Pruned 30%, OpenVINO INT8", "CPU"),
    "nano_openvino_int8_cpu": ("YOLO26n, OpenVINO INT8", "CPU"),
}


def section_deploy(bench: dict) -> str:
    if not bench:
        return """<section id="deploy"><div class="wrap"><p class="eyebrow">Quantization &amp; compression</p>
<h2>From checkpoint to edge engine</h2>{}</div></section>""".format(pending("export and benchmark runs"))
    rows, gpu_pts, cpu_pts, sizes = [], [], [], []
    for i, (k, r) in enumerate(bench.items(), 1):
        label, dev = VARIANT_LABELS.get(k, (k, "GPU" if r.get("device") == "cuda" else "CPU"))
        ci = 2 if "nano" in k else 1 if ("pruned" in k or "sparse" in k) else 0
        rows.append("<tr><td class='n'>{i}</td><td>{label}</td><td>{dev}</td><td class='n'>{mb}</td><td class='n'>{gz}</td>"
                    "<td class='n'>{m50}</td><td class='n'>{m}</td><td class='n'>{inf}</td><td class='n'>{e2e}</td>"
                    "<td class='n'>{fps}</td></tr>".format(
                        i=i, label=esc(label), dev=dev, mb=fmt(r.get("size_MB"), 1), gz=fmt(r.get("gzip_MB"), 1),
                        m50=fmt(r.get("mAP50")), m=fmt(r.get("mAP50_95")), inf=fmt(r.get("latency_inference_ms"), 1),
                        e2e=fmt(r.get("latency_end_to_end_ms"), 1), fps=fmt(r.get("fps_end_to_end"), 0)))
        if r.get("mAP50_95") is not None and r.get("latency_inference_ms"):
            (gpu_pts if dev == "GPU" else cpu_pts).append((i, label, r["latency_inference_ms"], r["mAP50_95"], ci))
        if r.get("size_MB") and dev == "GPU" or k.endswith("_cpu") and "pt" not in k:
            sizes.append((label, r.get("size_MB"), ci))
    sizes = sorted({s[0]: s for s in sizes if s[1]}.values(), key=lambda x: -x[1])
    return """
<section id="deploy"><div class="wrap">
<p class="eyebrow">Quantization &amp; compression</p>
<h2>From checkpoint to edge engine</h2>
<p class="lede">Every variant is validated on the same 3,512-image validation split. Latency is the median single-image
forward pass (batch 1, 640&nbsp;px) after warm-up; end-to-end adds pre- and post-processing. GPU: RTX 3060 12&nbsp;GB.
CPU: Ryzen 5 5500, 6 cores.</p>
<div class="duo">
  <div><h3>GPU: accuracy vs latency</h3>{gs}</div>
  <div><h3>CPU: accuracy vs latency</h3>{cs}</div>
</div>
<p class="legend"><span class="key"><i class="sw c0"></i>dense YOLO26m</span><span class="key"><i class="sw c1"></i>pruned / sparse</span>
<span class="key"><i class="sw c2"></i>YOLO26n</span><span>Dot numbers match the table rows. Click a column header to sort.</span></p>
<div class="tablewrap"><table id="vt">
<thead><tr><th class="n">#</th><th>Variant</th><th>Device</th><th class="n">File MB</th><th class="n">gzip MB</th><th class="n">mAP50</th>
<th class="n">mAP50-95</th><th class="n">Model ms</th><th class="n">End-to-end ms</th><th class="n">FPS</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<h3>On-disk size</h3>
{bars}
<p class="note">INT8 calibration used 300 (ONNX Runtime) or about 740 (OpenVINO NNCF, TensorRT entropy) training images.
In ONNX Runtime the detection-head output convolutions and the box decoding stay FP32, because INT8 rounding of box
coordinates costs the most accuracy. gzip size shows how much redundancy a format leaves, which is where unstructured
sparsity pays off.</p>
</div></section>""".format(gs=scatter(gpu_pts, "model latency, ms (log scale)", "mAP50-95") or pending("GPU runs"),
                           cs=scatter(cpu_pts, "model latency, ms (log scale)", "mAP50-95") or pending("CPU runs"),
                           rows="".join(rows), bars=hbars(sizes, "MB"))


def heldout_agreement() -> dict:
    """Median |Z_height - Z_ground| / Z_ground on labelled validation boxes, per class."""
    try:
        from distance import Camera
        cam = Camera.from_yaml(ROOT / "configs/camera_nuscenes_front.yaml")
    except Exception:
        return {}
    names = {0: "traffic_cone", 1: "barrier"}
    errs = {n: [] for n in names.values()}
    for lbl in (ROOT / "data/processed/target_yolo/labels/val").glob("nu_*.txt"):
        for line in lbl.read_text().splitlines():
            c, _, yc, _, h = line.split()
            if int(c) not in names:
                continue
            n = names[int(c)]
            hp, yb = float(h) * cam.height, (float(yc) + float(h) / 2) * cam.height
            if hp < 15 or yb - cam.cy < 30:
                continue
            zg = cam.fy * cam.mount_height_m / (yb - cam.cy)
            zh = cam.fy * cam.heights[n] / hp
            errs[n].append(abs(zh - zg) / zg)
    return {n: "{:.0f}%".format(100 * statistics.median(v)) for n, v in errs.items() if v}


def section_distance() -> str:
    demo = ROOT / "results/distance_demo"
    rows = []
    if (demo / "distances.csv").exists():
        with open(demo / "distances.csv") as f:
            rows = list(csv.DictReader(f))
    frames = []
    for p in sorted(demo.glob("*.jpg"))[:10]:
        uri = img_data_uri(p, width=1100, quality=80)
        if uri:
            frames.append((p.name, uri, [r for r in rows if r["image"] == p.name]))

    def det_item(d):
        z = "{:.1f} ± {:.1f} m".format(float(d["z_m"]), float(d["sigma_m"])) if d.get("z_m") else "–"
        zh = "{:.1f} m".format(float(d["z_height_m"])) if d.get("z_height_m") else "–"
        zg = "{:.1f} m".format(float(d["z_ground_m"])) if d.get("z_ground_m") else "n/a"
        x = "{:+.1f} m".format(float(d["x_m"])) if d.get("x_m") else "–"
        return ("<li><span class='cls {c}'>{n}</span> <b>{z}</b> <span class='muted'>height {zh} · ground {zg} · "
                "lateral {x}</span></li>").format(c=esc(d["class"]), n=esc(d["class"].replace("_", " ")), z=z, zh=zh, zg=zg, x=x)

    if frames:
        slides = []
        for i, (name, uri, dets) in enumerate(frames):
            dets = sorted(dets, key=lambda d: float(d["z_m"]) if d.get("z_m") else 1e9)[:8]
            slides.append('<figure class="slide"{hid}><img alt="Detections with distance estimates, {n}" src="{u}">'
                          '<figcaption><ul class="dets">{items}</ul></figcaption></figure>'.format(
                              hid="" if i == 0 else " hidden", n=esc(name), u=uri,
                              items="".join(det_item(d) for d in dets) or "<li>no detections</li>"))
        viewer = ('<div class="viewer">{}<div class="vctl"><button type="button" id="prev" aria-label="Previous frame">‹ Prev</button>'
                  '<span id="vpos" class="mono">1 / {}</span><button type="button" id="next" aria-label="Next frame">Next ›</button>'
                  '</div></div>').format("".join(slides), len(frames))
    else:
        viewer = pending("distance demo frames")

    cal = jload(ROOT / "results/height_calibration.json") or {}
    cc = cal.get("classes", {})
    agree = heldout_agreement()
    cal_rows = "".join(
        "<tr><td>{}</td><td class='n'>{:,}</td><td class='n'>{:.2f} m</td><td class='n'>{:.2f}–{:.2f} m</td>"
        "<td class='n'>{:.2f} m</td><td class='n'>{}</td></tr>".format(
            n.replace("_", " "), r["n"], r["median_m"], r["p25_m"], r["p75_m"], r["assumed_m"], agree.get(n, "–"))
        for n, r in cc.items())
    cal_html = """<h3>Height prior from labelled boxes</h3>
<p>The two estimators only agree if the assumed object heights match the camera geometry. Running the ground-plane
equation backwards over every well-resolved labelled cone and barrier in the training split gives the height each box
implies. The medians replace the textbook values in the nuImages camera file. The last column checks them on the
validation split: median disagreement between the two estimators on labelled boxes.</p>
<div class="tablewrap"><table><thead><tr><th>Class</th><th class="n">Boxes</th><th class="n">Median height</th>
<th class="n">Interquartile</th><th class="n">Textbook</th><th class="n">Val disagreement</th></tr></thead>
<tbody>{}</tbody></table></div>""".format(cal_rows) if cc else ""
    return """
<section id="distance"><div class="wrap">
<p class="eyebrow">Distance estimation</p>
<h2>How far is it?</h2>
<div class="split">
<div>
<p>Two independent monocular estimates from a pinhole camera model:</p>
<p class="eq"><span>Known height</span> Z = f<sub>y</sub> · H<sub>real</sub> / h<sub>pixels</sub></p>
<p class="eq"><span>Ground plane</span> Z = f<sub>y</sub> · h<sub>camera</sub> / (y<sub>bottom</sub> − c<sub>y</sub>)</p>
<p>Each estimate carries a propagated 1σ error (±2&nbsp;px box edges, ±15% object height, ±10&nbsp;px horizon,
±0.1&nbsp;m camera height), and the two are fused by inverse-variance weighting. Near objects lean on the ground
plane; far objects, where the ground-plane error grows with Z², lean on object height. Stop signs stand on posts and use
height only (0.75&nbsp;m US R1-1 face).</p>
</div>
<p class="callout">These are estimates, not measurements. The frames use the nominal nuScenes front-camera calibration
(f = 1266&nbsp;px at 1600×900, camera 1.5&nbsp;m above the road); per-vehicle calibration differs, and no dataset here
has ground-truth range to validate against. A robot needs its own checkerboard calibration in
<code>configs/camera_template.yaml</code>.</p>
</div>
{cal}
{viewer}
</div></section>""".format(viewer=viewer, cal=cal_html)


# ----------------------------------------------------------------------------- page
CSS = """
/* Layout: full-width bands like highway gantry signs; content in one 1080px column. */
:root{
  --bg:#eef0ec; --panel:#ffffff; --fg:#1a2226; --muted:#5b666b; --line:#d3d8d3;
  --accent:#d2520a; --sign:#155a9e; --lane:#c99a00;
  --c0:#d2520a; --c1:#155a9e; --c2:#2f7d4f; --c3:#8a5cc2; --c4:#b08600; --c5:#b0306a; --c6:#11756f;
  --display:"Barlow Condensed","Arial Narrow",sans-serif; --body:"IBM Plex Sans",system-ui,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Consolas,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#141a1c; --panel:#1c2427; --fg:#e4e8e3; --muted:#9aa5a6; --line:#2e393c;
  --accent:#ff7a2e; --sign:#5ea2e6; --lane:#e6bd3a;
  --c0:#ff7a2e; --c1:#5ea2e6; --c2:#5cbf83; --c3:#b892ec; --c4:#e6bd3a; --c5:#f07aae; --c6:#4fc9bf; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#141a1c; --panel:#1c2427; --fg:#e4e8e3; --muted:#9aa5a6; --line:#2e393c;
  --accent:#ff7a2e; --sign:#5ea2e6; --lane:#e6bd3a;
  --c0:#ff7a2e; --c1:#5ea2e6; --c2:#5cbf83; --c3:#b892ec; --c4:#e6bd3a; --c5:#f07aae; --c6:#4fc9bf; color-scheme:dark}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.6 var(--body);margin:0}
.wrap{max-width:1080px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
section{padding-block:56px;border-top:1px solid var(--line)}
h1,h2,h3{font-family:var(--display);text-wrap:balance;line-height:1.05;margin:0}
h1{font-size:clamp(44px,8vw,88px);font-weight:700;letter-spacing:-.5px;text-transform:uppercase}
h2{font-size:clamp(30px,4.5vw,44px);font-weight:600;margin-bottom:12px}
h3{font-size:22px;font-weight:600;margin:28px 0 10px}
p{max-width:68ch;margin:0 0 12px}
.lede{font-size:17px;color:var(--muted)}
.eyebrow{font:600 12px/1 var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent);margin-bottom:12px}
code,.mono{font-family:var(--mono);font-size:.9em}
.muted,.note{color:var(--muted)} .note{font-size:13px;margin-top:14px}
.pending{color:var(--muted);font-family:var(--mono);font-size:13px;border:1px dashed var(--line);padding:10px 14px;border-radius:4px}
.hero{padding-block:48px 40px;border-top:0;position:relative;overflow:hidden}
.hero::after{content:"";position:absolute;left:0;right:0;bottom:0;height:10px;
  background:repeating-linear-gradient(-45deg,var(--accent) 0 18px,transparent 18px 36px)}
.hero .sub{font-size:18px;max-width:60ch;color:var(--muted);margin-top:14px}
.heroimg{margin:28px 0 0}
.heroimg img{display:block;width:100%;border-radius:6px;border:1px solid var(--line)}
.heroimg figcaption{font:12px/1.4 var(--mono);color:var(--muted);margin-top:8px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:32px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:16px 18px;min-width:0}
.kpi b{display:block;font:600 44px/1 var(--display);color:var(--fg);font-variant-numeric:tabular-nums}
.kpi span{display:block;font-size:13px;color:var(--muted);margin-top:6px}
.kpi.hot b{color:var(--accent)}
.pipe{display:flex;flex-wrap:wrap;margin-top:28px;font:600 13px/1.2 var(--mono);text-transform:uppercase;letter-spacing:.06em}
.pipe a{flex:1 1 140px;color:var(--fg);text-decoration:none;padding:12px 14px;border:1px solid var(--line);background:var(--panel);margin:-1px 0 0 -1px}
.pipe a small{display:block;font:400 12px/1.35 var(--body);text-transform:none;letter-spacing:0;color:var(--muted);margin-top:4px}
.pipe a:hover{border-color:var(--accent);position:relative}
.tablewrap{overflow-x:auto;margin:18px 0;border:1px solid var(--line);border-radius:6px;background:var(--panel)}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{font:600 12px/1.3 var(--mono);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);white-space:nowrap}
#vt th{cursor:pointer} #vt th:hover{color:var(--accent)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tfoot td{color:var(--muted);border-bottom:0}
tbody tr:last-child td{border-bottom:0}
.split{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:24px;align-items:start}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.duo>div,.split>*{min-width:0}
@media (max-width:820px){.split,.duo{grid-template-columns:1fr}}
.facts{margin:18px 0;display:grid;gap:12px}
.facts div{border-left:3px solid var(--sign);padding-left:12px}
.facts dt{font:600 12px/1.3 var(--mono);text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.facts dd{margin:2px 0 0}
img.wide{width:100%;border-radius:4px;border:1px solid var(--line);margin-top:8px}
.fig{margin:18px 0;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px}
.chart{width:100%;height:auto;display:block;max-width:100%}
.chart .grid{stroke:var(--line);stroke-width:1}
.chart .axis{stroke:var(--muted);stroke-width:1}
.chart .tick{fill:var(--muted);font:11px var(--mono)}
.chart .axlabel{fill:var(--muted);font:12px var(--body)}
.chart .ln{fill:none;stroke-width:2.5;stroke-linejoin:round;stroke-linecap:round}
.chart .ln.dash{stroke-dasharray:6 5}
.chart .dotnum{fill:var(--bg);font:700 11px var(--mono);pointer-events:none}
.c0{stroke:var(--c0);fill:var(--c0);background:var(--c0)} .c1{stroke:var(--c1);fill:var(--c1);background:var(--c1)}
.c2{stroke:var(--c2);fill:var(--c2);background:var(--c2)} .c3{stroke:var(--c3);fill:var(--c3);background:var(--c3)}
.c4{stroke:var(--c4);fill:var(--c4);background:var(--c4)}
.c5{stroke:var(--c5);fill:var(--c5);background:var(--c5)} .c6{stroke:var(--c6);fill:var(--c6);background:var(--c6)}
.chart .ln.c0,.chart .ln.c1,.chart .ln.c2,.chart .ln.c3,.chart .ln.c4,.chart .ln.c5,.chart .ln.c6{fill:none}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin-top:8px}
.key{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:18px;height:4px;border-radius:2px}
.sw.dash{background:repeating-linear-gradient(90deg,var(--c3) 0 5px,transparent 5px 9px)}
.bars{display:grid;gap:6px;margin:12px 0}
.bar{display:grid;grid-template-columns:minmax(0,230px) minmax(0,1fr) 84px;gap:10px;align-items:center;font-size:13px}
.bt{height:12px;background:var(--line);border-radius:2px;overflow:hidden}
.bt i{display:block;height:100%}
.bv{font-family:var(--mono);text-align:right;font-variant-numeric:tabular-nums}
@media (max-width:560px){.bar{grid-template-columns:1fr 84px}.bt{grid-column:1/-1;grid-row:2}}
.eq{font-family:var(--mono);font-size:15px;background:var(--panel);border:1px solid var(--line);padding:8px 12px;border-radius:4px}
.eq span{display:inline-block;min-width:118px;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
.callout{border-left:4px solid var(--lane);background:var(--panel);padding:12px 16px;border-radius:0 6px 6px 0}
.viewer{margin-top:24px}
.slide{margin:0}
.slide img{width:100%;border-radius:6px 6px 0 0;display:block}
.slide figcaption{background:var(--panel);border:1px solid var(--line);border-top:0;border-radius:0 0 6px 6px;padding:10px 14px}
.dets{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:4px 18px;font-size:13px}
.cls{font:600 11px var(--mono);text-transform:uppercase;padding:1px 6px;border-radius:3px;color:#fff;background:#5b666b}
.cls.traffic_cone{background:#c4500c} .cls.barrier{background:#80660a} .cls.stop_sign{background:#b3202a}
.vctl{display:flex;justify-content:center;align-items:center;gap:16px;margin-top:12px}
button{font:600 14px var(--body);color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:8px 14px;cursor:pointer}
button:hover{border-color:var(--accent)}
button:focus-visible,a:focus-visible,th:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
pre{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px;font:13px/1.5 var(--mono)}
ul.limits{max-width:72ch;padding-left:20px} ul.limits li{margin-bottom:8px}
footer{padding-block:32px;color:var(--muted);font-size:13px;border-top:1px solid var(--line)}
@media (prefers-reduced-motion:no-preference){.kpi{animation:rise .5s ease-out both}.kpi:nth-child(2){animation-delay:.06s}
.kpi:nth-child(3){animation-delay:.12s}.kpi:nth-child(4){animation-delay:.18s}
@keyframes rise{from{transform:translateY(6px)}to{transform:none}}}
"""

JS = """
(function(){
  var s=[].slice.call(document.querySelectorAll('.slide')),i=0,pos=document.getElementById('vpos');
  function show(n){if(!s.length)return;s[i].hidden=true;i=(n+s.length)%s.length;s[i].hidden=false;if(pos)pos.textContent=(i+1)+' / '+s.length;}
  var p=document.getElementById('prev'),n=document.getElementById('next');
  if(p)p.addEventListener('click',function(){show(i-1)}); if(n)n.addEventListener('click',function(){show(i+1)});
  var t=document.getElementById('vt'); if(!t)return;
  [].forEach.call(t.tHead.rows[0].cells,function(th,c){th.tabIndex=0;function sort(){
    var rows=[].slice.call(t.tBodies[0].rows),asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
    rows.sort(function(a,b){var x=a.cells[c].textContent.replace(/,/g,''),y=b.cells[c].textContent.replace(/,/g,'');
      var fx=parseFloat(x),fy=parseFloat(y);if(!isNaN(fx)&&!isNaN(fy))return asc?fx-fy:fy-fx;return asc?x.localeCompare(y):y.localeCompare(x);});
    rows.forEach(function(r){t.tBodies[0].appendChild(r)});}
    th.addEventListener('click',sort);th.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();sort();}});});
})();
"""


def kpis(best_tl: dict, bench: dict) -> str:
    cand_file = ROOT / "runs/target/deployment_candidate.txt"
    cand = cand_file.read_text().strip() if cand_file.exists() else (
        max(best_tl, key=lambda k: best_tl[k] or 0) if best_tl else None)
    items = []
    if cand and best_tl.get(cand):
        items.append(("hot", "{:.3f}".format(best_tl[cand]), "val mAP50-95, YOLO26m ({})".format(RUN_LABELS.get(cand, cand))))
    b = bench.get("base_pt_fp16", {})
    gpu = [(k, r) for k, r in bench.items() if r.get("device") == "cuda" and r.get("latency_inference_ms")]
    if b.get("latency_inference_ms") and gpu:
        k, fast = min(gpu, key=lambda kr: kr[1]["latency_inference_ms"])
        items.append(("", "{:.1f}×".format(b["latency_inference_ms"] / fast["latency_inference_ms"]),
                      "faster on GPU: {} vs PyTorch FP16".format(VARIANT_LABELS.get(k, (k,))[0])))
        if b.get("mAP50_95") and fast.get("mAP50_95"):
            items.append(("", "{:.0f}%".format(100 * fast["mAP50_95"] / b["mAP50_95"]), "of dense mAP50-95 kept by that engine"))
    o32, o8 = bench.get("base_onnx_fp32_cpu", {}), bench.get("base_onnx_int8_cpu", {})
    if o32.get("size_MB") and o8.get("size_MB"):
        items.append(("", "{:.1f}×".format(o32["size_MB"] / o8["size_MB"]), "smaller file, ONNX FP32 → INT8"))
    if not items:
        return ""
    return '<div class="kpis">{}</div>'.format("".join(
        '<div class="kpi {}"><b>{}</b><span>{}</span></div>'.format(c, v, esc(t)) for c, v, t in items))


def hero_image() -> str:
    """The busiest distance-demo frame: the project's whole output in one picture."""
    demo = ROOT / "results/distance_demo"
    if not (demo / "distances.csv").exists():
        return ""
    with open(demo / "distances.csv") as f:
        counts = {}
        for r in csv.DictReader(f):
            counts[r["image"]] = counts.get(r["image"], 0) + 1
    if not counts:
        return ""
    name = max(counts, key=counts.get)
    uri = img_data_uri(demo / name, width=1600, quality=82)
    if not uri:
        return ""
    return ('<figure class="heroimg"><img alt="Road works scene with cones and barriers boxed and labelled with distances" '
            'src="{}"><figcaption>nuImages validation frame {} · {} detections · distances fused from object height and '
            'ground plane (nominal calibration)</figcaption></figure>').format(uri, esc(name), counts[name])


def main() -> None:
    bench = jload(ROOT / "results/benchmark/benchmark.json") or {}
    tl_bench = jload(ROOT / "results/transfer_learning/benchmark.json") or {}
    tl_bench.update(jload(ROOT / "results/transfer_learning_l/benchmark.json") or {})
    data_html = section_data()
    tl_html, best_tl = section_transfer(tl_bench)
    page = """<title>Road Hazard Perception</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>{css}</style>
<header class="hero"><div class="wrap">
<p class="eyebrow">Robotics perception · YOLO26 · RTX 3060</p>
<h1>Cones, barriers,<br>stop signs</h1>
<p class="sub">A camera detector for navigation hazards, trained by transfer learning, then pruned, quantized and
exported for edge hardware, with a monocular distance estimate for every detection.</p>
{hero_img}
{kpis}
<nav class="pipe" aria-label="Pipeline stages">
<a href="#data">Data<small>BDD100K · nuImages · COCO</small></a>
<a href="#transfer">Transfer learning<small>COCO → road → target</small></a>
<a href="#pruning">Pruning<small>channels and weights</small></a>
<a href="#distill">Distillation<small>YOLO26m teaches YOLO26n</small></a>
<a href="#deploy">Quantization<small>ONNX · OpenVINO · TensorRT INT8</small></a>
<a href="#distance">Distance<small>pinhole + ground plane</small></a>
</nav>
</div></header>
{data}{tl}{prune}{distill}{deploy}{dist}
<section id="limits"><div class="wrap">
<p class="eyebrow">Scope</p>
<h2>What these numbers do and don't show</h2>
<ul class="limits">
<li>Stop-sign validation boxes mix human COCO labels with teacher pseudo-labels on nuImages frames; stop-sign scores partly measure agreement with the teacher.</li>
<li>COCO images do not label cones or barriers, so a cone in a COCO stop-sign photo counts as a false positive.</li>
<li>Distances are uncalibrated estimates (see above). No range ground truth exists in these datasets.</li>
<li>Latency is measured on a desktop GPU and CPU; Jetson-class hardware will be slower, but TensorRT and OpenVINO engines carry over to those targets.</li>
<li>nuImages is CC BY-NC-SA 4.0: these weights are for non-commercial demonstration.</li>
</ul>
<h3>Reproduce</h3>
<pre>python scripts/prepare_bdd100k.py --extract
python scripts/prepare_target.py
python scripts/pseudo_label_stop_signs.py --teacher weights/yolo26l.pt
python scripts/calibrate_heights.py --labels data/processed/target_yolo/labels/train --write-camera
bash scripts/run_pipeline.sh     # transfer-learning runs
bash scripts/run_phase2.sh       # pruning, quantization, export, benchmarks, this report</pre>
</div></section>
<footer><div class="wrap">Generated by <code>scripts/make_report.py</code> from the run outputs in this repository.</div></footer>
<script>{js}</script>""".format(css=CSS, kpis=kpis(best_tl, bench), hero_img=hero_image(), data=data_html, tl=tl_html, prune=section_pruning(),
                                distill=section_distill(best_tl, tl_bench), deploy=section_deploy(bench), dist=section_distance(), js=JS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print("wrote {} ({:.1f} KB)".format(OUT, OUT.stat().st_size / 1024))


if __name__ == "__main__":
    main()
