#!/usr/bin/env python3
"""Inspect and relabel red-five classes in ImageFolder-style datasets.

This script finds class directories that look like 5m/5p/5s labels,
reports them, and can relabel red-five aliases to canonical 0m/0p/0s.

Default behavior is dry-run. Use --apply to make changes.
"""

from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
RED_MARKERS = ("aka", "red", "r")
TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class LabelInfo:
    raw: str
    canonical: str | None
    is_tile: bool
    is_five_like: bool
    is_red_five: bool


def _normalize(raw: str) -> str:
    return "".join(ch for ch in raw.lower() if ch.isalnum())


def parse_label(raw: str) -> LabelInfo:
    """Parse a tile label and determine canonical mapping metadata."""
    n = _normalize(raw)

    # Canonical tile labels: 1m-9m, 1p-9p, 1s-9s, 1z-7z, 0m/0p/0s.
    if re.fullmatch(r"[0-9][mps]", n):
        rank = int(n[0])
        suit = n[1]
        is_five_like = suit in "mps" and rank in (0, 5)
        return LabelInfo(
            raw=raw,
            canonical=n,
            is_tile=(rank == 0 or 1 <= rank <= 9),
            is_five_like=is_five_like,
            is_red_five=(rank == 0 and suit in "mps"),
        )
    if re.fullmatch(r"[1-7]z", n):
        return LabelInfo(
            raw=raw,
            canonical=n,
            is_tile=True,
            is_five_like=False,
            is_red_five=False,
        )

    # Alias patterns like red_5m, 5m_red, aka5p, 5sr, 0m_red, etc.
    tokens = [t for t in TOKEN_SPLIT_RE.split(raw.lower()) if t]
    joined = "".join(tokens)

    suit = None
    rank = None

    m = re.search(r"([0-9])([mps])", joined)
    if m:
        rank = int(m.group(1))
        suit = m.group(2)
    else:
        m2 = re.search(r"([mps])([0-9])", joined)
        if m2:
            suit = m2.group(1)
            rank = int(m2.group(2))

    if suit is None or rank is None:
        return LabelInfo(
            raw=raw,
            canonical=None,
            is_tile=False,
            is_five_like=False,
            is_red_five=False,
        )

    is_red = rank == 0 or any(marker in joined for marker in RED_MARKERS)
    canonical_rank = 0 if (rank == 5 and is_red) or rank == 0 else rank
    canonical = f"{canonical_rank}{suit}"

    is_tile = canonical_rank == 0 or 1 <= canonical_rank <= 9
    is_five_like = rank in (0, 5)
    is_red_five = canonical_rank == 0 and suit in "mps"
    return LabelInfo(
        raw=raw,
        canonical=canonical if is_tile else None,
        is_tile=is_tile,
        is_five_like=is_five_like,
        is_red_five=is_red_five,
    )


def infer_class_dirs(root: Path) -> dict[str, list[Path]]:
    """Find class directories under common dataset layouts.

    Supports:
    - root/<class>/*
    - root/<split>/<class>/* for split in {train,val,test}
    """
    out: dict[str, list[Path]] = {}

    def add_dir(path: Path):
        label = path.name
        out.setdefault(label, []).append(path)

    for child in root.iterdir():
        if not child.is_dir():
            continue
        if child.name.lower() in {"train", "val", "valid", "test"}:
            for maybe_class in child.iterdir():
                if maybe_class.is_dir():
                    add_dir(maybe_class)
        else:
            add_dir(child)

    return out


def count_images(path: Path) -> int:
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def unique_destination(dest_dir: Path, file_name: str) -> Path:
    candidate = dest_dir / file_name
    if not candidate.exists():
        return candidate
    stem = Path(file_name).stem
    suffix = Path(file_name).suffix
    i = 1
    while True:
        candidate = dest_dir / f"{stem}__dup{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def move_class_dir(src: Path, dst: Path, apply: bool) -> tuple[int, int]:
    """Move image files from src class dir to dst class dir.

    Returns (moved_files, collisions).
    """
    moved = 0
    collisions = 0
    files = [p for p in src.rglob("*") if p.is_file()]

    if apply:
        dst.mkdir(parents=True, exist_ok=True)

    for file in files:
        target = dst / file.name
        if target.exists():
            collisions += 1
            target = unique_destination(dst, file.name)
        moved += 1
        if apply:
            shutil.move(str(file), str(target))

    if apply:
        # Remove now-empty tree bottom-up.
        for d in sorted((p for p in src.rglob("*") if p.is_dir()), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
        if src.exists() and not any(src.iterdir()):
            src.rmdir()

    return moved, collisions


def inspect(root: Path, class_dirs: dict[str, list[Path]]) -> None:
    rows = []
    for label, dirs in sorted(class_dirs.items()):
        info = parse_label(label)
        if not info.is_five_like:
            continue
        total_images = sum(count_images(d) for d in dirs)
        rows.append((label, info.canonical, info.is_red_five, len(dirs), total_images))

    if not rows:
        print("No 5m/5p/5s-like labels found.")
        return

    print(f"Dataset: {root}")
    print("\n5-like labels found:")
    print("label\tcanonical\tred_five\tdirs\timages")
    for label, canonical, is_red, dir_count, total_images in rows:
        red_str = "yes" if is_red else "no"
        print(f"{label}\t{canonical}\t{red_str}\t{dir_count}\t{total_images}")


def relabel(class_dirs: dict[str, list[Path]], apply: bool) -> int:
    operations = []
    for label, dirs in sorted(class_dirs.items()):
        info = parse_label(label)
        if not info.is_red_five or info.canonical is None:
            continue
        if label == info.canonical:
            continue
        for src in dirs:
            dst = src.parent / info.canonical
            operations.append((label, info.canonical, src, dst))

    if not operations:
        print("No red-five relabel operations needed.")
        return 0

    print("Planned relabel operations:")
    for old_label, new_label, src, dst in operations:
        print(f"- {old_label} -> {new_label}: {src} -> {dst}")

    if not apply:
        print("\nDry-run only. Re-run with --apply to execute moves.")
        return 0

    total_moved = 0
    total_collisions = 0
    for _, _, src, dst in operations:
        moved, collisions = move_class_dir(src, dst, apply=True)
        total_moved += moved
        total_collisions += collisions

    print("\nRelabel complete.")
    print(f"Moved files: {total_moved}")
    print(f"Name collisions handled: {total_collisions}")
    return len(operations)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect/relabel red-five aliases to 0m/0p/0s in dataset class dirs."
    )
    parser.add_argument("dataset_root", type=Path, help="Dataset root directory")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply relabel moves (default is dry-run)",
    )

    args = parser.parse_args()
    root: Path = args.dataset_root

    if not root.exists() or not root.is_dir():
        raise SystemExit(f"dataset_root does not exist or is not a directory: {root}")

    class_dirs = infer_class_dirs(root)
    if not class_dirs:
        raise SystemExit(f"No class directories found under: {root}")

    inspect(root, class_dirs)
    relabel(class_dirs, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
