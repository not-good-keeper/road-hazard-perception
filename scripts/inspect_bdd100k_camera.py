"""Summarize whether BDD100K source annotations include camera intrinsics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", type=Path, default=Path("data/100k"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/bdd100k_camera_metadata.json"))
    args = parser.parse_args()

    files = sorted(args.labels_root.rglob("*.json"))
    if not files:
        raise FileNotFoundError("No per-image JSON labels found under {}".format(args.labels_root))
    coverage = Counter()
    examples = []
    for path in files:
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            coverage["unreadable"] += 1
            continue
        if not isinstance(item, dict):
            coverage["not_object"] += 1
            continue
        camera = item.get("intrinsics")
        if isinstance(camera, dict) and camera.get("focal") and camera.get("center"):
            coverage["intrinsics_present"] += 1
            if len(examples) < 10:
                examples.append({
                    "file": str(path),
                    "name": item.get("name"),
                    "focal": camera.get("focal"),
                    "center": camera.get("center"),
                })
        else:
            coverage["intrinsics_missing"] += 1

    report = {
        "annotation_files_scanned": len(files),
        "coverage": dict(coverage),
        "intrinsics_examples": examples,
        "interpretation": (
            "Intrinsics are per-frame metadata when present; missing values must not be replaced "
            "with guessed camera calibration. BDD100K provides no physical object heights or "
            "ground-truth range in these detection labels."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
