#!/usr/bin/env python3
"""Convert detector bootstrap JSONL annotations into YOLO label files.

Input format: one JSON object per line produced by scripts/annotate_detector.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

CLASS_NAMES = [
    "hand_bottom",
    "hand_right",
    "hand_top",
    "hand_left",
    "discard",
    "called",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {idx}: {e}") from e
    return rows


def select_split(key: str, train_ratio: float, val_ratio: float) -> str:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    if bucket < train_ratio:
        return "train"
    if bucket < train_ratio + val_ratio:
        return "val"
    return "test"


def yolo_line(class_name: str, bbox: dict) -> str:
    class_id = CLASS_TO_ID[class_name]
    x = float(bbox["x"])
    y = float(bbox["y"])
    w = float(bbox["width"])
    h = float(bbox["height"])
    cx = x + w / 2.0
    cy = y + h / 2.0
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def ensure_dirs(root: Path) -> None:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml(root: Path) -> None:
    text = "\n".join(
        [
            f"path: {root}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
            *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)],
            "",
        ]
    )
    (root / "data.yaml").write_text(text, encoding="utf-8")


def convert(
    rows: list[dict],
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    copy_images: bool,
) -> dict[str, int]:
    ensure_dirs(output_dir)
    write_data_yaml(output_dir)

    split_counts = {"train": 0, "val": 0, "test": 0, "labels": 0, "skipped": 0}

    review_csv = output_dir / "review_manifest.csv"
    with review_csv.open("w", newline="", encoding="utf-8") as rf:
        writer = csv.writer(rf)
        writer.writerow(["image", "split", "region_count", "unknown_regions"])

        for row in rows:
            image_path = Path(str(row.get("image", "")))
            if not image_path.exists():
                split_counts["skipped"] += 1
                continue

            regions = row.get("regions", [])
            if not isinstance(regions, list):
                split_counts["skipped"] += 1
                continue

            split = select_split(str(image_path), train_ratio, val_ratio)
            split_counts[split] += 1

            stem = image_path.stem
            img_out = output_dir / "images" / split / image_path.name
            lbl_out = output_dir / "labels" / split / f"{stem}.txt"

            yolo_rows = []
            unknown = 0
            for region in regions:
                if not isinstance(region, dict):
                    continue
                class_name = region.get("class_name")
                bbox = region.get("bbox")
                if class_name not in CLASS_TO_ID or not isinstance(bbox, dict):
                    unknown += 1
                    continue
                yolo_rows.append(yolo_line(class_name, bbox))

            lbl_out.write_text("\n".join(yolo_rows) + ("\n" if yolo_rows else ""), encoding="utf-8")
            split_counts["labels"] += 1

            if copy_images:
                shutil.copy2(image_path, img_out)
            else:
                if img_out.exists() or img_out.is_symlink():
                    img_out.unlink()
                img_out.symlink_to(image_path.resolve())

            writer.writerow([str(image_path), split, len(yolo_rows), unknown])

    return split_counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert detector JSONL to YOLO dataset")
    parser.add_argument("annotations", type=Path, help="Input JSONL from annotate_detector.py")
    parser.add_argument("output_dir", type=Path, help="Output YOLO dataset directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images instead of symlinking into dataset directory",
    )
    args = parser.parse_args()

    if not args.annotations.exists():
        raise SystemExit(f"annotations file not found: {args.annotations}")
    if args.train_ratio < 0 or args.val_ratio < 0 or args.train_ratio + args.val_ratio > 1:
        raise SystemExit("Invalid split ratios: require 0 <= train,val and train+val <= 1")

    rows = read_jsonl(args.annotations)
    stats = convert(
        rows,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        copy_images=args.copy_images,
    )

    print(f"Converted {len(rows)} rows")
    print(f"Images by split: train={stats['train']} val={stats['val']} test={stats['test']}")
    print(f"Label files written: {stats['labels']}")
    print(f"Rows skipped: {stats['skipped']}")
    print(f"Review manifest: {args.output_dir / 'review_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
