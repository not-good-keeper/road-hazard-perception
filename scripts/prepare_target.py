"""Build the 3-class target dataset: traffic_cone, barrier, stop_sign.

Sources (all human-annotated):
  * nuImages front-camera keyframes (mviola/nuImages-cam-front parquet export):
    `movable_object.trafficcone` -> traffic_cone, `movable_object.barrier` -> barrier.
    Every other nuImages class is dropped; frames without cones/barriers are kept
    as negatives.
  * COCO 2017 images that contain the `stop sign` category -> stop_sign.

Caveat kept in the report: nuImages does not annotate stop signs and COCO does not
annotate cones or barriers, so each source has unlabeled instances of the other
source's classes. `pseudo_label_stop_signs.py` can optionally reduce this for
nuImages frames.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

CLASSES = ["traffic_cone", "barrier", "stop_sign"]
NU_MAP = {"movable_object.trafficcone": 0, "movable_object.barrier": 1}


def yolo_line(cls: int, x: float, y: float, w: float, h: float, iw: int, ih: int) -> str | None:
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(iw), x + w), min(float(ih), y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return "{} {:.6f} {:.6f} {:.6f} {:.6f}".format(
        cls, (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih, (x2 - x1) / iw, (y2 - y1) / ih)


def convert_nuimages(parquet_dir: Path, out: Path, counts: Counter) -> None:
    import pyarrow.parquet as pq
    from PIL import Image

    for split, pattern in (("train", "train-*.parquet"), ("val", "validation-*.parquet")):
        files = sorted(parquet_dir.glob(pattern))
        if not files:
            raise FileNotFoundError("No nuImages parquet for {} in {}".format(split, parquet_dir))
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        names = None
        index = 0
        for f in files:
            table = pq.ParquetFile(f)
            if names is None:
                feats = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]
                names = feats["objects"]["categories"]["feature"]["names"]
            for batch in table.iter_batches(batch_size=64, columns=["image", "objects"]):
                for row in batch.to_pylist():
                    img_bytes = row["image"]["bytes"]
                    stem = "nu_{}_{:06d}".format(split, index)
                    index += 1
                    iw, ih = Image.open(io.BytesIO(img_bytes)).size
                    lines = []
                    for box, cat in zip(row["objects"]["bbox"], row["objects"]["categories"]):
                        cls = NU_MAP.get(names[cat])
                        if cls is None:
                            continue
                        line = yolo_line(cls, *box, iw, ih)
                        if line:
                            lines.append(line)
                            counts["{}/{}".format(split, CLASSES[cls])] += 1
                    (out / "images" / split / (stem + ".jpg")).write_bytes(img_bytes)
                    (out / "labels" / split / (stem + ".txt")).write_text("\n".join(lines))
                    counts["{}/nuimages_images".format(split)] += 1
                    if not lines:
                        counts["{}/nuimages_negatives".format(split)] += 1
        print("nuImages {}: {} images".format(split, index))


def coco_split(image_id: int, val_fraction: float) -> str:
    digest = hashlib.md5(str(image_id).encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 0xFFFFFFFF < val_fraction else "train"


def fetch(url: str, dest: Path) -> bool:
    import urllib.request
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for _ in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            dest.write_bytes(data)
            return True
        except Exception:  # retry transient network errors
            continue
    return False


def convert_coco(ann_zip: Path, cache: Path, out: Path, val_fraction: float, counts: Counter) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    with zipfile.ZipFile(ann_zip) as zf:
        for coco_split_name in ("train2017", "val2017"):
            doc = json.loads(zf.read("annotations/instances_{}.json".format(coco_split_name)))
            stop_id = next(c["id"] for c in doc["categories"] if c["name"] == "stop sign")
            images = {im["id"]: im for im in doc["images"]}
            boxes: dict[int, list] = {}
            for a in doc["annotations"]:
                if a["category_id"] == stop_id:
                    boxes.setdefault(a["image_id"], []).append(a)
            for image_id, anns in boxes.items():
                im = images[image_id]
                jobs.append((coco_split_name, im, anns))
    print("COCO images with stop signs: {}".format(len(jobs)))

    def work(job):
        coco_split_name, im, anns = job
        src = cache / im["file_name"]
        ok = fetch("http://images.cocodataset.org/{}/{}".format(coco_split_name, im["file_name"]), src)
        return job, ok

    with cf.ThreadPoolExecutor(16) as pool:
        for (coco_split_name, im, anns), ok in pool.map(work, jobs):
            if not ok:
                counts["coco_download_failed"] += 1
                continue
            split = coco_split(im["id"], val_fraction)
            stem = "coco_{:012d}".format(im["id"])
            lines = []
            for a in anns:
                # COCO crowd boxes cover groups; keep them out of the box targets.
                if a.get("iscrowd"):
                    continue
                line = yolo_line(2, *a["bbox"], im["width"], im["height"])
                if line:
                    lines.append(line)
                    counts["{}/stop_sign".format(split)] += 1
            img_dir, lbl_dir = out / "images" / split, out / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            (img_dir / (stem + ".jpg")).write_bytes((cache / im["file_name"]).read_bytes())
            (lbl_dir / (stem + ".txt")).write_text("\n".join(lines))
            counts["{}/coco_images".format(split)] += 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nuimages-dir", type=Path, default=Path("data/raw/nuimages_cam_front"))
    p.add_argument("--coco-ann-zip", type=Path, default=Path("data/raw/coco/annotations_trainval2017.zip"))
    p.add_argument("--coco-cache", type=Path, default=Path("data/raw/coco/images"))
    p.add_argument("--out", type=Path, default=Path("data/processed/target_yolo"))
    p.add_argument("--coco-val-fraction", type=float, default=0.15)
    p.add_argument("--skip-nuimages", action="store_true")
    p.add_argument("--skip-coco", action="store_true")
    args = p.parse_args()

    counts: Counter = Counter()
    if not args.skip_nuimages:
        convert_nuimages(args.nuimages_dir, args.out, counts)
    if not args.skip_coco:
        convert_coco(args.coco_ann_zip, args.coco_cache, args.out, args.coco_val_fraction, counts)

    names = "\n".join("  {}: {}".format(i, n) for i, n in enumerate(CLASSES))
    (args.out / "data.yaml").write_text(
        "path: {}\ntrain: images/train\nval: images/val\nnames:\n{}\n".format(
            args.out.resolve().as_posix(), names))
    report_path = args.out / "preparation_report.json"
    old = json.loads(report_path.read_text()) if report_path.exists() else {}
    old.update(counts)
    report_path.write_text(json.dumps(dict(sorted(old.items())), indent=2))
    print(json.dumps(dict(sorted(old.items())), indent=2))


if __name__ == "__main__":
    main()
