#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-genai>=1.0",
#     "python-dotenv>=1.0",
#     "pillow>=10.0",
# ]
# ///
"""Bootstrap detector annotations for Mahjong Soul screenshots using Gemini.

Outputs one JSON object per image (JSONL), with normalized [0,1] bboxes:
{
  "image": "sample-images/IMG_0001.PNG",
  "width": 2532,
  "height": 1170,
  "regions": [
    {
      "class_name": "hand_bottom",
      "bbox": {"x": 0.12, "y": 0.74, "width": 0.64, "height": 0.18},
      "confidence": 0.92
    }
  ]
}
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
from pathlib import Path
import subprocess

CLASS_NAMES = (
    "hand_bottom",
    "hand_right",
    "hand_top",
    "hand_left",
    "discard",
    "called",
)

CLASS_ALIASES = {
    "bottom_hand": "hand_bottom",
    "handbottom": "hand_bottom",
    "bottom": "hand_bottom",
    "right_hand": "hand_right",
    "handright": "hand_right",
    "right": "hand_right",
    "top_hand": "hand_top",
    "handtop": "hand_top",
    "top": "hand_top",
    "left_hand": "hand_left",
    "handleft": "hand_left",
    "left": "hand_left",
    "discards": "discard",
    "discard_pile": "discard",
    "pond": "discard",
    "calls": "called",
    "melds": "called",
    "open_meld": "called",
}

PROMPT = """You are annotating Mahjong Soul screenshots for detector training.

Return only JSON with this structure:
{
  "regions": [
    {
      "class_name": "one of: hand_bottom, hand_right, hand_top, hand_left, discard, called",
      "bbox": {
        "x": "left in normalized [0,1]",
        "y": "top in normalized [0,1]",
        "width": "normalized [0,1]",
        "height": "normalized [0,1]"
      },
      "confidence": "normalized [0,1] optional"
    }
  ]
}

Rules:
- Produce broad region boxes that cover each area in view.
- Include every visible region class.
- If unsure, still provide best-effort box and lower confidence.
- Use class names exactly as specified.
"""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "regions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "class_name": {"type": "STRING"},
                    "bbox": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "NUMBER"},
                            "y": {"type": "NUMBER"},
                            "width": {"type": "NUMBER"},
                            "height": {"type": "NUMBER"},
                        },
                        "required": ["x", "y", "width", "height"],
                    },
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["class_name", "bbox"],
            },
        }
    },
    "required": ["regions"],
}


def normalize_class_name(raw: str) -> str | None:
    s = "".join(ch for ch in raw.lower() if ch.isalnum() or ch == "_")
    if s in CLASS_NAMES:
        return s
    return CLASS_ALIASES.get(s)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def sanitize_region(region: dict) -> dict | None:
    raw_name = str(region.get("class_name", "")).strip()
    class_name = normalize_class_name(raw_name)
    if class_name is None:
        return None

    bbox = region.get("bbox") or {}
    try:
        x = _clamp01(float(bbox["x"]))
        y = _clamp01(float(bbox["y"]))
        w = _clamp01(float(bbox["width"]))
        h = _clamp01(float(bbox["height"]))
    except (KeyError, TypeError, ValueError):
        return None

    # Drop near-empty boxes.
    if w < 1e-4 or h < 1e-4:
        return None

    # Keep box within image bounds in normalized space.
    if x + w > 1.0:
        w = max(0.0, 1.0 - x)
    if y + h > 1.0:
        h = max(0.0, 1.0 - y)
    if w < 1e-4 or h < 1e-4:
        return None

    confidence = region.get("confidence", 0.0)
    try:
        conf = _clamp01(float(confidence))
    except (TypeError, ValueError):
        conf = 0.0

    return {
        "class_name": class_name,
        "bbox": {"x": x, "y": y, "width": w, "height": h},
        "confidence": conf,
    }


def sanitize_annotation(data: dict) -> list[dict]:
    regions = data.get("regions", [])
    if not isinstance(regions, list):
        return []

    cleaned: list[dict] = []
    seen = set()
    for region in regions:
        if not isinstance(region, dict):
            continue
        out = sanitize_region(region)
        if out is None:
            continue

        # De-duplicate exact class+bbox repeats.
        b = out["bbox"]
        key = (
            out["class_name"],
            round(b["x"], 5),
            round(b["y"], 5),
            round(b["width"], 5),
            round(b["height"], 5),
        )
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(out)

    return cleaned


def get_image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.width, im.height


def iter_images(path: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    return sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts
    )


def annotate_image(client, image_path: Path) -> dict:
    from google.genai import types

    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime:
        mime = "image/png"

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[
            PROMPT,
            types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
        ),
    )
    text = (response.text or "").strip()
    return json.loads(text) if text else {"regions": []}


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_env_tpl(path: Path) -> None:
    """Set unset variables from an env file whose op:// values are 1Password
    secret references, which are read with the 1Password CLI."""
    from dotenv import dotenv_values

    for key, value in dotenv_values(path).items():
        if not value or os.environ.get(key):
            continue
        if value.startswith("op://"):
            try:
                proc = subprocess.run(
                    ["op", "read", "--no-newline", value],
                    capture_output=True,
                    text=True,
                )
            except FileNotFoundError:
                raise SystemExit(
                    f"{key} is stored in 1Password, but the 1Password CLI (op) "
                    "is not installed"
                ) from None
            if proc.returncode != 0:
                raise SystemExit(
                    f"The 1Password CLI could not read {key} ({value}): "
                    f"{proc.stderr.strip()}"
                )
            value = proc.stdout
        os.environ[key] = value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap detector region annotations with Gemini"
    )
    parser.add_argument("image_dir", type=Path, help="Directory containing screenshots")
    parser.add_argument("output", type=Path, help="Output JSONL path")
    parser.add_argument("--limit", type=int, default=0, help="Max images to process")
    args = parser.parse_args()

    if not args.image_dir.exists() or not args.image_dir.is_dir():
        raise SystemExit(f"image_dir does not exist or is not a directory: {args.image_dir}")

    load_env_tpl(Path(__file__).resolve().parent.parent / ".env.tpl")

    from google import genai

    client = genai.Client()

    images = iter_images(args.image_dir)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"No images found in: {args.image_dir}")

    print(f"Processing {len(images)} images from {args.image_dir}")
    for i, image in enumerate(images, start=1):
        print(f"[{i}/{len(images)}] {image}")
        raw = annotate_image(client, image)
        regions = sanitize_annotation(raw)
        width, height = get_image_size(image)
        row = {
            "image": str(image),
            "width": width,
            "height": height,
            "regions": regions,
        }
        append_jsonl(args.output, row)

    print(f"Wrote annotations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
