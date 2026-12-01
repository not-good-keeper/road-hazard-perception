"""Monocular distance estimation for detected cones, barriers and stop signs.

Two independent pinhole-camera estimators:

1. Known object height:   Z = fy * H_real / h_pixels
   Needs the camera focal length (pixels) and a real-world height per class.
2. Flat ground plane:     Z = fy * cam_height / (y_bottom - horizon_y)
   Needs focal length, the camera's mounting height, and a level camera
   (horizon_y = cy). Only valid for objects standing on the road surface, so
   it is not used for stop signs (mounted on posts).

Both return metres along the optical axis and are fused by inverse-variance
weighting (see `estimate`), which also yields a 1-sigma uncertainty. Neither is validated against
ground-truth range in this project: the datasets used carry no per-object
distances. Treat outputs as estimates whose accuracy depends entirely on the
calibration file and on the height assumptions below.

CLI demo:
    python scripts/distance.py --weights runs/target/.../best.pt --source img_or_dir \
        --camera configs/camera_nuscenes_front.yaml --out results/distance_demo
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

# Text drawn on each box, in the "Cone, 1.5m" form the assignment asks for.
LABELS = {"traffic_cone": "Cone", "barrier": "Barrier", "stop_sign": "Stop Sign"}

# Nominal physical heights (metres) of the box each class is labelled with.
# Override them in the camera YAML (`object_heights_m`) for your own objects.
DEFAULT_HEIGHTS_M = {
    "traffic_cone": 0.70,  # common 28-inch road cone
    "barrier": 1.00,       # nuImages barriers vary (jersey barriers ~0.8 m, fences >1 m)
    "stop_sign": 0.75,     # US R1-1 sign face, 30 in; the COCO box covers the octagon only
}
GROUND_CLASSES = {"traffic_cone", "barrier"}


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    mount_height_m: float | None = None
    heights: dict | None = None

    @classmethod
    def from_yaml(cls, path: Path) -> "Camera":
        cfg = yaml.safe_load(Path(path).read_text())
        heights = dict(DEFAULT_HEIGHTS_M)
        heights.update(cfg.get("object_heights_m") or {})
        return cls(cfg["fx"], cfg["fy"], cfg["cx"], cfg["cy"], cfg["width"], cfg["height"],
                   cfg.get("mount_height_m"), heights)

    def scaled_to(self, width: int, height: int) -> "Camera":
        """Intrinsics for an image resized from the calibrated resolution."""
        sx, sy = width / self.width, height / self.height
        return Camera(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, width, height,
                      self.mount_height_m, self.heights)


def distance_from_height(cam: Camera, cls_name: str, y1: float, y2: float) -> float | None:
    h_real = (cam.heights or DEFAULT_HEIGHTS_M).get(cls_name)
    h_px = y2 - y1
    if h_real is None or h_px < 2:
        return None
    return cam.fy * h_real / h_px


def distance_from_ground(cam: Camera, cls_name: str, y2: float) -> float | None:
    if cam.mount_height_m is None or cls_name not in GROUND_CLASSES:
        return None
    dy = y2 - cam.cy
    if dy <= 1:  # contact point at or above the horizon: no ground intersection
        return None
    return cam.fy * cam.mount_height_m / dy


def lateral_offset(cam: Camera, x_center: float, depth: float) -> float:
    """Signed lateral offset in metres (positive = right of the optical axis)."""
    return (x_center - cam.cx) * depth / cam.fx


PIXEL_SIGMA = 2.0         # box-edge localisation noise, pixels
HEIGHT_REL_SIGMA = 0.15   # real objects vary ~15% around the nominal class height
HORIZON_SIGMA = 10.0      # horizon row uncertainty, pixels (~0.45 deg of pitch at f=1266 px)
CAM_HEIGHT_SIGMA = 0.10   # camera mounting-height uncertainty, metres


def estimate(cam: Camera, cls_name: str, xyxy) -> dict:
    """Fuse both estimators by inverse-variance weighting.

    First-order error propagation:
      known height:  sigma_Z = Z * sqrt((sigma_px / h_px)^2 + rel_height_sigma^2)
      ground plane:  sigma_Z = sqrt((Z^2 / (fy * h_cam))^2 * (sigma_px^2 + sigma_horizon^2)
                                    + (Z * sigma_hcam / h_cam)^2)       (grows as Z^2 near the horizon)
    """
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    z_h = distance_from_height(cam, cls_name, y1, y2)
    z_g = distance_from_ground(cam, cls_name, y2)
    est = []
    if z_h is not None:
        est.append((z_h, z_h * math.hypot(PIXEL_SIGMA / max(y2 - y1, 1.0), HEIGHT_REL_SIGMA)))
    if z_g is not None:
        hc = cam.mount_height_m
        est.append((z_g, math.hypot(z_g ** 2 / (cam.fy * hc) * math.hypot(PIXEL_SIGMA, HORIZON_SIGMA),
                                    z_g * CAM_HEIGHT_SIGMA / hc)))
    if est:
        w = [1 / s ** 2 for _, s in est]
        z = sum(wi * zi for wi, (zi, _) in zip(w, est)) / sum(w)
        sigma = (1 / sum(w)) ** 0.5
    else:
        z = sigma = None
    return {
        "class": cls_name,
        "z_height_m": z_h,
        "z_ground_m": z_g,
        "z_m": z,
        "sigma_m": sigma,
        "x_m": None if z is None else lateral_offset(cam, (x1 + x2) / 2, z),
    }


def run_demo(weights: str, source: str, camera_yaml: Path, out: Path, conf: float, imgsz: int,
             device=None) -> None:
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)
    base_cam = Camera.from_yaml(camera_yaml)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    colours = {"traffic_cone": (12, 110, 235), "barrier": (0, 170, 210), "stop_sign": (40, 30, 200)}  # BGR
    font = cv2.FONT_HERSHEY_DUPLEX
    for r in model.predict(source, conf=conf, imgsz=imgsz, stream=True, verbose=False, device=device):
        img = r.orig_img.copy()
        h, w = img.shape[:2]
        cam = base_cam.scaled_to(w, h)
        scale = w / 1600  # overlay sizes are tuned for 1600-px-wide frames
        dets = []
        for box, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                             r.boxes.conf.cpu().numpy()):
            name = r.names[int(c)]
            est = estimate(cam, name, box)
            est.update({"image": Path(r.path).name, "conf": float(s)})
            rows.append(est)
            dets.append((est, box, name))
        # Far objects first, so labels of near objects (which matter most) are drawn on top.
        dets.sort(key=lambda d: -(d[0]["z_m"] or 0))
        for est, box, name in dets:
            x1, y1, x2, y2 = map(int, box)
            col = colours.get(name, (80, 200, 80))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, max(2, int(3 * scale)), cv2.LINE_AA)
        placed = []  # label rectangles already drawn; nearest objects claim space first
        for est, box, name in reversed(dets):
            if est["z_m"] is None:
                continue
            x1, y1, x2, y2 = map(int, box)
            col = colours.get(name, (80, 200, 80))
            big = "{}, {:.1f}m".format(LABELS.get(name, name), est["z_m"])
            small = " +/-{:.1f}".format(est["sigma_m"])
            fs = (0.7 if est["z_m"] < 25 else 0.5) * max(scale, 0.5) * 1.3
            (bw, bh), base = cv2.getTextSize(big, font, fs, 1)
            (sw, _), _ = cv2.getTextSize(small, font, fs * 0.6, 1)
            pad = int(5 * scale) + 2
            tx, ty = max(0, min(x1, w - (bw + sw + 2 * pad))), max(bh + 2 * pad, y1 - 2)  # keep inside frame
            rect = (tx, ty - bh - 2 * pad, tx + bw + sw + 2 * pad, ty)
            if any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in placed):
                continue
            placed.append(rect)
            cv2.rectangle(img, rect[:2], rect[2:], col, -1)
            cv2.putText(img, big, (tx + pad, ty - pad), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, small, (tx + pad + bw, ty - pad), font, fs * 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        # Legend strip
        x = int(16 * scale) + 4
        for name, col in colours.items():
            label = name.replace("_", " ")
            (lw, lh), _ = cv2.getTextSize(label, font, 0.7 * scale + 0.2, 1)
            y = h - int(16 * scale) - 4
            cv2.rectangle(img, (x - 6, y - lh - 8), (x + lw + 6, y + 6), col, -1)
            cv2.putText(img, label, (x, y), font, 0.7 * scale + 0.2, (255, 255, 255), 1, cv2.LINE_AA)
            x += lw + 22
        cv2.imwrite(str(out / Path(r.path).name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    import csv
    with open(out / "distances.csv", "w", newline="") as f:
        fields = ["image", "class", "conf", "z_m", "sigma_m", "z_height_m", "z_ground_m", "x_m"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote {} detections to {}".format(len(rows), out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--camera", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/distance_demo"))
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: GPU if available)")
    a = p.parse_args()
    run_demo(a.weights, a.source, a.camera, a.out, a.conf, a.imgsz, a.device)


if __name__ == "__main__":
    main()
