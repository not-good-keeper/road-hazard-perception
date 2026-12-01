"""Convert official per-image BDD100K detection annotations to YOLO format.

BDD100K's detection labels contain ten broad road-scene categories. In
particular, "traffic sign" does not mean "stop sign"; this script preserves
the source taxonomy and never re-labels it as a stop sign.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


CLASSES = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]
ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}
SPLITS = ("train", "val", "test")


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract an archive while rejecting paths that escape destination."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError("Unsafe path in archive: {}".format(member.filename))
        zf.extractall(destination)


def find_split_dirs(root: Path, kind: str, split: str) -> list[Path]:
    """Find image or per-image annotation folders across common BDD layouts."""
    if kind == "images":
        patterns = ("images/100k/{}/".format(split), "images/{}/".format(split), "{}/".format(split))
        suffix = ".jpg"
    else:
        patterns = (
            "labels/100k/{}/".format(split),
            "labels/det_20/{}".format(split),
            "labels/{}/".format(split),
            "{}/".format(split),  # 2018 per-image release: JSON beside each JPG
        )
        suffix = ".json"
    found = []
    for pattern in patterns:
        candidate = root / Path(pattern)
        if candidate.is_dir():
            found.append(candidate)
    if not found:
        raise FileNotFoundError(
            "Could not find {} directory for split '{}' under {}".format(kind, split, root)
        )
    return found


def locate_file(directories: Iterable[Path], stem: str, suffix: str) -> Path | None:
    for directory in directories:
        candidate = directory / (stem + suffix)
        if candidate.is_file():
            return candidate
    return None


def object_list(document: Any) -> list[dict[str, Any]]:
    """Read BDD's per-image JSON or merged-frame JSON representation."""
    if isinstance(document, dict):
        frames = document.get("frames")
        if isinstance(frames, list) and frames:
            return frames[0].get("objects", []) or []
        return document.get("labels", []) or []
    if isinstance(document, list):
        return document
    return []


def box_coordinates(obj: dict[str, Any]) -> tuple[float, float, float, float] | None:
    box = obj.get("box2d")
    if not isinstance(box, dict):
        return None
    try:
        return tuple(float(box[key]) for key in ("x1", "y1", "x2", "y2"))  # type: ignore[return-value]
    except (KeyError, TypeError, ValueError):
        return None


def link_image(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    if mode == "hardlink":
        try:
            os.link(str(source), str(target))
            return
        except OSError:
            pass
    shutil.copy2(str(source), str(target))


def convert_split(source_root: Path, output_root: Path, split: str, link_mode: str) -> Counter:
    image_dirs = find_split_dirs(source_root, "images", split)
    label_dirs = find_split_dirs(source_root, "labels", split)
    images_out = output_root / "images" / split
    labels_out = output_root / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    image_paths = sorted({p for directory in image_dirs for p in directory.glob("*.jpg")})
    if not image_paths:
        raise FileNotFoundError("No JPG images found for split '{}'".format(split))
    counts: Counter = Counter()
    missing_json = 0
    malformed = 0

    for image_path in image_paths:
        json_path = locate_file(label_dirs, image_path.stem, ".json")
        lines = []
        if json_path is None:
            missing_json += 1
        else:
            try:
                document = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                malformed += 1
                document = None
            for obj in object_list(document):
                category = ALIASES.get(obj.get("category"), obj.get("category"))
                if category not in CLASSES:
                    continue
                coords = box_coordinates(obj)
                if coords is None:
                    continue
                x1, y1, x2, y2 = coords
                width, height = 1280.0, 720.0
                # Clamp coordinates to the official 1280x720 image canvas.
                x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
                y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                xc, yc = (x1 + x2) / (2.0 * width), (y1 + y2) / (2.0 * height)
                bw, bh = (x2 - x1) / width, (y2 - y1) / height
                class_id = CLASSES.index(category)
                lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(class_id, xc, yc, bw, bh))
                counts[category] += 1

        # Empty label files are valid YOLO negatives and preserve image/label
        # correspondence for frames with no recognized detection objects.
        (labels_out / (image_path.stem + ".txt")).write_text(
            "\n".join(lines), encoding="utf-8"
        )
        link_image(image_path, images_out / image_path.name, link_mode)

    counts["__images__"] = len(image_paths)
    counts["__missing_json__"] = missing_json
    counts["__malformed_json__"] = malformed
    return counts


def write_dataset_yaml(output_root: Path) -> None:
    names = "\n".join("  {}: {!r}".format(i, name) for i, name in enumerate(CLASSES))
    content = "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{}\n".format(names)
    (output_root / "data.yaml").write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("data/100k"),
                        help="Root containing <split>/ folders (or images/100k and labels/100k)")
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/bdd100k_yolo"))
    parser.add_argument("--images-zip", type=Path, default=Path("data/raw/bdd100k_images_100k.zip"))
    parser.add_argument("--labels-zip", type=Path, default=Path("data/raw/bdd100k_labels.zip"))
    parser.add_argument("--extract", action="store_true", help="Extract the configured ZIPs first")
    parser.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink",
                        help="Hardlinks avoid duplicating the large image set when supported")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    if args.extract:
        if not args.images_zip.is_file() or not args.labels_zip.is_file():
            print("Both image and label ZIPs must exist before extraction.", file=sys.stderr)
            return 2
        safe_extract(args.images_zip, source_root.parent)  # archives contain a top-level 100k/
        safe_extract(args.labels_zip, source_root.parent)

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in args.splits:
        summary[split] = convert_split(source_root, args.output_root, split, args.link_mode)
    write_dataset_yaml(args.output_root)

    report = {
        split: {
            "images": counts.pop("__images__"),
            "missing_json": counts.pop("__missing_json__"),
            "malformed_json": counts.pop("__malformed_json__"),
            "boxes_by_class": dict(counts),
        }
        for split, counts in summary.items()
    }
    (args.output_root / "preparation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print("YOLO data config: {}".format((args.output_root / "data.yaml").resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
