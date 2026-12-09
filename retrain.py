r"""Fine-tune the YOLO model on the original dataset plus frames captured by
Stalzone Vision Assist (F4 or the auto collector).

Run with the Python from your ultralytics venv, for example:
  C:\Users\User\Desktop\yolo-project\.venv\Scripts\python.exe retrain.py

The original dataset is NOT modified: a working dataset is assembled from hard
links (copies as a fallback), then training starts from best.pt and the result
is exported to ONNX with a dynamic input size.
"""

import argparse
import os
import re
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def add_split(src_root: Path, dst_root: Path, split: str) -> int:
    count = 0
    missing = 0
    img_dir = src_root / split / "images"
    if not img_dir.is_dir():
        return 0
    for img in img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXT:
            continue
        link_or_copy(img, dst_root / "images" / split / img.name)
        lbl = src_root / split / "labels" / (img.stem + ".txt")
        if lbl.exists():
            link_or_copy(lbl, dst_root / "labels" / split / lbl.name)
        else:
            # A lost label would silently teach "nothing is here".
            missing += 1
            print(f"warning: no label for {img.name}, skipped")
            (dst_root / "images" / split / img.name).unlink(missing_ok=True)
            continue
        count += 1
    if missing:
        print(f"{split}: {missing} images without labels were skipped")
    return count


def read_names(data_yaml: Path) -> dict[int, str]:
    """Parse the `names:` mapping of an Ultralytics data.yaml."""
    names: dict[int, str] = {}
    inside = False
    for line in data_yaml.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("names:"):
            inside = True
            continue
        if inside:
            match = re.match(r"\s*(\d+)\s*:\s*(.+)", line)
            if match:
                names[int(match.group(1))] = match.group(2).strip().strip("'\"")
            elif line and not line.startswith((" ", "\t")):
                break
    return names


def split_off_validation(dst_root: Path, fraction: float = 0.1) -> int:
    """Move a slice of the training images into `valid`."""
    train_imgs = sorted((dst_root / "images" / "train").iterdir())
    moved = 0
    for img in train_imgs[: max(1, int(len(train_imgs) * fraction))]:
        for kind in ("images", "labels"):
            src = dst_root / kind / "train" / img.name
            if kind == "labels":
                src = src.with_suffix(".txt")
            dst = dst_root / kind / "valid" / src.name
            if src.exists():
                src.replace(dst)
        moved += 1
    return moved


def add_captures(captures: Path, dst_root: Path) -> int:
    count = 0
    img_dir = captures / "images"
    if not img_dir.is_dir():
        return 0
    for img in img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXT:
            continue
        link_or_copy(img, dst_root / "images" / "train" / img.name)
        lbl = captures / "labels" / (img.stem + ".txt")
        if lbl.exists():
            link_or_copy(lbl, dst_root / "labels" / "train" / lbl.name)
        else:
            # No label file means "nothing here": a valid negative example.
            (dst_root / "labels" / "train" / (img.stem + ".txt")).write_text("", encoding="utf-8")
        count += 1
    return count


def main() -> None:
    home = Path(os.environ.get("USERPROFILE", str(Path.home())))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(home / "Desktop/yolo-project/runs/detect/test_v16i_b/weights/best.pt"),
                    help="starting weights (.pt, not .onnx)")
    ap.add_argument("--original", default=str(home / "Desktop/test.v16i.yolov8"),
                    help="original dataset root with train/ and valid/")
    ap.add_argument("--captures", default=str(home / "Desktop/sva_dataset"),
                    help="folder written by the app's collector")
    ap.add_argument("--out", default="sva_finetune", help="run name under runs/detect")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr", type=float, default=0.001, help="low LR for fine-tuning")
    ap.add_argument("--no-original", action="store_true",
                    help="train only on captured frames (fast, but may forget old data)")
    ap.add_argument("--dry-run", action="store_true",
                    help="only assemble the dataset and print the summary")
    args = ap.parse_args()

    work = Path(args.out + "_dataset").resolve()
    # Rebuild from scratch: stale hardlinks from an earlier run would keep
    # deleted frames and old labels in the dataset.
    if work.exists():
        shutil.rmtree(work)
    for split in ("train", "valid"):
        (work / "images" / split).mkdir(parents=True, exist_ok=True)
        (work / "labels" / split).mkdir(parents=True, exist_ok=True)

    captured = add_captures(Path(args.captures), work)
    print(f"captured frames added: {captured}")
    if captured == 0:
        print("Nothing captured yet: play with the collector enabled or press F4 in game.")
        return

    if not args.no_original:
        original = Path(args.original)
        added_train = add_split(original, work, "train")
        added_val = add_split(original, work, "valid")
        print(f"original frames: train={added_train}, valid={added_val}")

    valid_count = len(list((work / "images" / "valid").iterdir()))
    if valid_count == 0:
        moved = split_off_validation(work)
        print(f"valid was empty: moved {moved} frames from train for validation")

    names = {}
    if not args.no_original:
        names = read_names(Path(args.original) / "data.yaml")
    if not names:
        names = {0: "0", 1: "1"}
    names_text = "".join(f"  {index}: '{name}'\n" for index, name in sorted(names.items()))
    yaml_path = work / "data.yaml"
    yaml_path.write_text(
        f"path: {work.as_posix()}\ntrain: images/train\nval: images/valid\n"
        f"names:\n{names_text}",
        encoding="utf-8",
    )

    if args.dry_run:
        print(f"dry run: dataset assembled at {work}")
        return

    from ultralytics import YOLO

    model = YOLO(args.base)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        lr0=args.lr,
        project="runs/detect",
        name=args.out,
        exist_ok=True,
    )
    best = Path("runs/detect") / args.out / "weights" / "best.pt"
    onnx = YOLO(str(best)).export(format="onnx", dynamic=True)
    print(f"\nDone. Load this model in the app: {onnx}")


if __name__ == "__main__":
    main()
