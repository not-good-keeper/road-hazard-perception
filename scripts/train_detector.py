"""Train or fine-tune an Ultralytics detector (transfer learning entry point).

The starting weights decide what kind of run this is:
  * an official checkpoint such as yolo26m.pt   -> COCO-pretrained transfer learning
  * a checkpoint from a previous stage (best.pt) -> staged transfer (e.g. COCO -> BDD -> target)
  * a model YAML such as yolo26m.yaml            -> training from random initialisation
`--freeze N` keeps the first N modules fixed (backbone-only feature extraction).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/bdd100k_yolo/subset.yaml"))
    parser.add_argument("--model", default="yolo26m.pt",
                        help="Checkpoint (.pt) for transfer learning or model YAML for scratch training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--time", type=float, default=None,
                        help="Training budget in hours; overrides --epochs and fits the LR schedule to it")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=float, default=-1,
                        help="-1 lets Ultralytics pick a batch size from available GPU memory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA device index, or 'cpu'")
    parser.add_argument("--freeze", type=int, default=0, help="Freeze the first N model modules")
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of the train list to use")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--close-mosaic", type=int, default=3)
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", default="train")
    parser.add_argument("--cache", choices=("false", "ram", "disk"), default="false")
    parser.add_argument("--distill", default=None,
                        help="Teacher checkpoint for knowledge distillation (features + head outputs)")
    parser.add_argument("--dis", type=float, default=6.0, help="Distillation loss weight")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError("Dataset YAML not found: {}".format(args.data))

    import torch
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA GPU")
    if torch.cuda.is_available():
        print("GPU: {} ({:.1f} GiB)".format(
            torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
        torch.backends.cudnn.benchmark = True

    if args.resume:
        last = args.project / args.name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True)
        return

    model = YOLO(args.model)
    extra = {} if args.lr0 is None else {"lr0": args.lr0}
    if args.distill:
        extra.update(distill_model=os.path.abspath(args.distill), dis=args.dis)
    if args.time:
        extra["time"] = args.time
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=int(args.batch) if args.batch >= 1 or args.batch == -1 else args.batch,
        device=args.device,
        workers=args.workers,
        amp=True,
        cache=False if args.cache == "false" else args.cache,
        optimizer=args.optimizer,
        freeze=args.freeze or None,
        fraction=args.fraction,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        project=os.path.abspath(args.project),  # Path.resolve() can stay relative on py3.9/Windows
        name=args.name,
        exist_ok=True,
        seed=42,
        deterministic=False,
        plots=True,
        save=True,
        **extra,
    )


if __name__ == "__main__":
    main()
