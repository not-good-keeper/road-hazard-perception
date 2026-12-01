"""Write a YOLO data YAML that trains on a fixed random subset of a prepared split.

Image-list files keep the full dataset on disk while letting a short time budget
train on a reproducible sample. The same seed always selects the same images.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml


def sample(images_dir: Path, n: int, seed: int) -> list[str]:
    files = sorted(p.resolve().as_posix() for p in images_dir.glob("*.jpg"))
    if not files:
        raise FileNotFoundError("No JPG images in {}".format(images_dir))
    if n <= 0 or n >= len(files):
        return files
    return sorted(random.Random(seed).sample(files, n))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/processed/bdd100k_yolo"))
    p.add_argument("--train", type=int, default=20000, help="0 = all training images")
    p.add_argument("--val", type=int, default=2500, help="0 = all validation images")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="subset")
    args = p.parse_args()

    root = args.root.resolve()
    src = yaml.safe_load((root / "data.yaml").read_text())
    train = sample(root / "images" / "train", args.train, args.seed)
    val = sample(root / "images" / "val", args.val, args.seed)
    (root / "{}_train.txt".format(args.name)).write_text("\n".join(train) + "\n")
    (root / "{}_val.txt".format(args.name)).write_text("\n".join(val) + "\n")
    cfg = {
        "path": root.as_posix(),
        "train": "{}_train.txt".format(args.name),
        "val": "{}_val.txt".format(args.name),
        "names": src["names"],
    }
    out = root / "{}.yaml".format(args.name)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("{} train / {} val images -> {}".format(len(train), len(val), out))


if __name__ == "__main__":
    main()
