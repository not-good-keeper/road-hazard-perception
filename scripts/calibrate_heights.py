"""Estimate per-class physical heights from labelled boxes and ground-plane geometry.

For an object standing on flat ground, the ground-plane range of its box bottom
fixes its distance, and the box height then implies its physical height:

    Z = fy * h_cam / (y_bottom - cy)        H = Z * h_pixels / fy

Run over thousands of human-labelled boxes, the median H is a height prior that
is consistent with the camera model used at inference. It inherits any error in
the camera height and pitch, so it is a self-consistency calibration, not a
measurement of the objects.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

from distance import Camera

CLASSES = {0: "traffic_cone", 1: "barrier"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, default=Path("data/processed/target_yolo/labels/val"))
    p.add_argument("--camera", type=Path, default=Path("configs/camera_nuscenes_front.yaml"))
    p.add_argument("--min-px", type=float, default=15, help="Skip boxes shorter than this")
    p.add_argument("--min-below-horizon", type=float, default=30, help="Skip box bottoms this close to the horizon (px)")
    p.add_argument("--out", type=Path, default=Path("results/height_calibration.json"))
    p.add_argument("--write-camera", action="store_true", help="Store the medians in the camera YAML")
    a = p.parse_args()

    cam = Camera.from_yaml(a.camera)
    heights: dict[int, list[float]] = {c: [] for c in CLASSES}
    for lbl in a.labels.glob("nu_*.txt"):
        for line in lbl.read_text().splitlines():
            c, _, yc, _, h = line.split()
            c = int(c)
            if c not in CLASSES:
                continue
            h_px, y_bottom = float(h) * cam.height, (float(yc) + float(h) / 2) * cam.height
            if h_px < a.min_px or y_bottom - cam.cy < a.min_below_horizon:
                continue
            z = cam.fy * cam.mount_height_m / (y_bottom - cam.cy)
            heights[c].append(z * h_px / cam.fy)

    report = {"camera": str(a.camera), "camera_height_m": cam.mount_height_m, "classes": {}}
    for c, name in CLASSES.items():
        v = sorted(heights[c])
        q = lambda f: v[int(f * (len(v) - 1))]
        report["classes"][name] = {"n": len(v), "median_m": round(statistics.median(v), 3),
                                   "p25_m": round(q(0.25), 3), "p75_m": round(q(0.75), 3),
                                   "assumed_m": cam.heights[name]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    if a.write_camera:
        cfg = yaml.safe_load(a.camera.read_text())
        for name, r in report["classes"].items():
            cfg["object_heights_m"][name] = r["median_m"]
        text = a.camera.read_text().split("object_heights_m:")[0]
        text += "object_heights_m:\n"
        text += "  # traffic_cone and barrier: medians from scripts/calibrate_heights.py over labelled nuImages\n"
        text += "  # boxes under this calibration (self-consistent with it, not independently measured)\n"
        for name, v in cfg["object_heights_m"].items():
            text += "  {}: {}\n".format(name, v)
        a.camera.write_text(text)


if __name__ == "__main__":
    main()
