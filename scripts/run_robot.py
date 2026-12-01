"""Streaming perception node: camera/video in, hazards with distances out.

Works with any exported variant (.pt, .engine, .onnx, *_openvino_model). Prints
one JSON line per frame, which a planner can read from stdout:

    {"frame": 12, "t_ms": 9.8, "hazards": [{"cls": "traffic_cone", "conf": 0.91,
     "z_m": 7.4, "sigma_m": 0.5, "x_m": -1.2}, ...]}

Examples:
    python scripts/run_robot.py --weights weights/export/pruned30/trt_int8.engine --source 0 --show
    python scripts/run_robot.py --weights runs/target/m_coco/weights/best.pt --source drive.mp4 --save out.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yolo_prune_modules  # noqa: F401  (pickled classes of pruned checkpoints)
from distance import Camera, estimate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", default="0", help="Camera index, video file, image folder or list file")
    p.add_argument("--camera", type=Path, default=Path("configs/camera_nuscenes_front.yaml"))
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: per format)")
    p.add_argument("--max-range", type=float, default=60.0, help="Ignore hazards estimated beyond this (m)")
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", type=Path, default=None, help="Write an annotated MP4")
    a = p.parse_args()

    import cv2
    from ultralytics import YOLO

    device = a.device or ("cpu" if a.weights.endswith((".onnx", "_openvino_model", "_openvino_model/")) else 0)
    model = YOLO(a.weights, task="detect")
    base = Camera.from_yaml(a.camera)
    source = int(a.source) if a.source.isdigit() else a.source
    writer, cam, fps_ema = None, None, None
    for i, r in enumerate(model.predict(source, conf=a.conf, imgsz=a.imgsz, device=device, stream=True,
                                        verbose=False, half=str(device) != "cpu" and a.weights.endswith(".pt"))):
        t0 = time.perf_counter()
        img = r.orig_img
        h, w = img.shape[:2]
        if cam is None or (cam.width, cam.height) != (w, h):
            cam = base.scaled_to(w, h)
        hazards = []
        for box, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            est = estimate(cam, r.names[int(c)], box)
            if est["z_m"] is None or est["z_m"] > a.max_range:
                continue
            hazards.append({"cls": est["class"], "conf": round(s, 3), "z_m": round(est["z_m"], 2),
                            "sigma_m": round(est["sigma_m"], 2), "x_m": round(est["x_m"], 2),
                            "box": [round(v, 1) for v in box]})
        hazards.sort(key=lambda d: d["z_m"])
        frame_ms = sum(r.speed.values()) + (time.perf_counter() - t0) * 1000
        fps_ema = 1000 / frame_ms if fps_ema is None else 0.9 * fps_ema + 0.1 * 1000 / frame_ms
        print(json.dumps({"frame": i, "t_ms": round(frame_ms, 1), "hazards": hazards}), flush=True)

        if a.show or a.save:
            vis = img.copy()
            for d in hazards:
                x1, y1, x2, y2 = map(int, d["box"])
                col = {"traffic_cone": (12, 110, 235), "barrier": (0, 170, 210), "stop_sign": (40, 30, 200)}[d["cls"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis, "{:.1f} m".format(d["z_m"]), (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_DUPLEX, 0.6, col, 1)
            cv2.putText(vis, "{:.0f} FPS  {}".format(fps_ema, Path(a.weights).name), (12, 28),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
            if a.save:
                if writer is None:
                    a.save.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(a.save), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
                writer.write(vis)
            if a.show:
                cv2.imshow("hazards", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    if writer is not None:
        writer.release()


if __name__ == "__main__":
    sys.exit(main())
