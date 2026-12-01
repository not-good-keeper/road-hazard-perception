"""Pick validation frames that show all three classes at a range of distances.

Writes a text file of image paths (Ultralytics accepts it as a `source`).
Selection is deterministic: frames with the most labelled cones/barriers, frames
with stop signs (human COCO labels and nuImages pseudo-labels), spread out so
no two frames are adjacent in the split.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/processed/target_yolo"))
    p.add_argument("--out", type=Path, default=Path("results/demo_images.txt"))
    a = p.parse_args()

    stats = []
    for lbl in sorted((a.root / "labels" / "val").glob("*.txt")):
        c = Counter(int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip())
        stats.append((lbl.stem, c))
    pick: list[str] = []

    def far(stem: str) -> bool:
        if not stem.startswith("nu_"):
            return stem not in pick
        i = int(stem.rsplit("_", 1)[1])
        return all(not u.startswith("nu_") or abs(int(u.rsplit("_", 1)[1]) - i) >= 10 for u in pick)

    def take(cands, n):
        added = 0
        for stem, _ in cands:
            if added == n:
                break
            if far(stem):
                pick.append(stem)
                added += 1

    nu = [s for s in stats if s[0].startswith("nu_")]
    take(sorted(nu, key=lambda s: -(s[1][0] + s[1][1]))[:200:5], 4)  # busy cone/barrier scenes, spaced out
    take(sorted([s for s in nu if s[1][0] >= 2 and s[1][1] == 0], key=lambda s: -s[1][0])[:60:3], 2)  # cone lines
    take([s for s in nu if s[1][2] > 0][::7], 2)  # stop signs in driving scenes
    take([s for s in stats if s[0].startswith("coco_")][::40], 2)  # COCO stop signs
    a.out.parent.mkdir(parents=True, exist_ok=True)
    paths = [str((a.root / "images" / "val" / (s + ".jpg")).resolve()) for s in pick]
    a.out.write_text("\n".join(paths) + "\n")
    print("{} demo frames -> {}".format(len(paths), a.out))


if __name__ == "__main__":
    main()
