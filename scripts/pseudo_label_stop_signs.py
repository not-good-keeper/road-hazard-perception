"""Add teacher-model stop-sign boxes to nuImages frames (which never label stop signs).

Without this step, every real stop sign visible in a nuImages frame is a training
"background" example, teaching the detector to ignore stop signs in exactly the
driving scenes we care about. A COCO-pretrained detector (COCO contains a
human-labelled `stop sign` class) labels them at a high confidence threshold.

These boxes are pseudo-labels, not human annotations. Every added box is listed in
`pseudo_labels.json` so they can be reviewed, counted, or removed, and the report
keeps them separate from the human-labelled COCO stop signs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COCO_STOP_SIGN = 11  # class index in the 80-class COCO model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/processed/target_yolo"))
    p.add_argument("--teacher", default="yolo26l.pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--min-height", type=float, default=12, help="Ignore boxes shorter than this (px)")
    a = p.parse_args()

    record_path = a.root / "pseudo_labels.json"
    if record_path.exists():
        raise SystemExit("Pseudo-labels already applied ({}); re-run prepare_target.py first.".format(record_path))

    from ultralytics import YOLO
    teacher = YOLO(a.teacher)
    record = {"teacher": a.teacher, "conf": a.conf, "imgsz": a.imgsz, "boxes": []}
    for split in ("train", "val"):
        files = sorted((a.root / "images" / split).glob("nu_*.jpg"))
        added = 0
        def predictions():
            # Small chunks: a list source is decoded into memory all at once.
            for i in range(0, len(files), 32):
                chunk = [str(f) for f in files[i:i + 32]]
                yield from teacher.predict(chunk, imgsz=a.imgsz, conf=a.conf, classes=[COCO_STOP_SIGN],
                                           device=0, half=True, verbose=False, batch=8)

        for r in predictions():
            if len(r.boxes) == 0:
                continue
            ih, iw = r.orig_shape
            lines = []
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                if y2 - y1 < a.min_height:
                    continue
                lines.append("2 {:.6f} {:.6f} {:.6f} {:.6f}".format(
                    (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih, (x2 - x1) / iw, (y2 - y1) / ih))
                record["boxes"].append({"split": split, "image": Path(r.path).name, "conf": round(c, 4),
                                        "xyxy": [round(v, 1) for v in (x1, y1, x2, y2)]})
            if lines:
                label = a.root / "labels" / split / (Path(r.path).stem + ".txt")
                old = label.read_text().strip()
                label.write_text("\n".join(([old] if old else []) + lines))
                added += len(lines)
        print("{}: added {} pseudo-labelled stop signs over {} nuImages frames".format(split, added, len(files)))
        record["{}_added".format(split)] = added
    record_path.write_text(json.dumps(record, indent=2))
    # Ultralytics caches parsed labels; drop the caches so the new boxes are read.
    for cache in (a.root / "labels").glob("*.cache"):
        cache.unlink()


if __name__ == "__main__":
    main()
