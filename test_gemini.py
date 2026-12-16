#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-genai>=1.0",
#     "python-dotenv>=1.0",
# ]
# ///
"""Test Mahjong Soul OCR using Gemini Flash."""

import json
import os
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values
from google import genai
from google.genai import types


def load_env_tpl(path: Path) -> None:
    """Set unset variables from an env file whose op:// values are 1Password
    secret references, which are read with the 1Password CLI."""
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


load_env_tpl(Path(__file__).parent / ".env.tpl")

SCHEMA_PATH = Path(__file__).parent / "schema.json"
SAMPLE_DIR = Path(__file__).parent / "sample-images"

PROMPT_TEMPLATE = """\
You are analyzing a Mahjong Soul (Majsoul) screenshot. Extract ALL \
visible game state as JSON matching the schema below.

TILE NOTATION:
- Man/Characters: 1m-9m (red five = 0m)
- Pin/Circles: 1p-9p (red five = 0p)
- Sou/Bamboo: 1s-9s (red five = 0s)
- Honors: 1z=East, 2z=South, 3z=West, 4z=North, \
5z=Haku, 6z=Hatsu, 7z=Chun
- Use '?' for tiles you cannot identify

IMPORTANT GUIDELINES:
- List hand tiles left-to-right as they appear
- The drawn tile (tsumo) is the rightmost tile separated by a gap
- For discards, note sideways tiles as riichi declarations
- Identify red fives (they have a red color/dot) as 0m/0p/0s
- Calls are shown near each player's corner
- Dora indicators are on top of the wall in the center
- Player at bottom is seat 0, right is seat 1, top is seat 2, \
left is seat 3
- Read scores from the center display
- Note any Maka AI ratings (small numbers on/near tiles)
- Note any pending actions (Pon/Chii/Kan/Ron/Tsumo/Skip buttons)
- Use empty string "" for nullable fields that are not visible

JSON SCHEMA:
{schema}
"""

# Tile type inlined (no $ref support in Gemini response_schema)
TILE_SCHEMA = {"type": "STRING", "description": "Tile shorthand"}

DISCARD_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "tile": TILE_SCHEMA,
        "is_tsumogiri": {"type": "BOOLEAN"},
        "is_riichi_declaration": {"type": "BOOLEAN"},
        "was_called": {"type": "BOOLEAN"},
    },
    "required": ["tile"],
}

CALL_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "type": {
            "type": "STRING",
            "enum": [
                "chii", "pon",
                "open_kan", "closed_kan", "added_kan",
            ],
        },
        "tiles": {
            "type": "ARRAY",
            "items": TILE_SCHEMA,
        },
        "called_from": {
            "type": "STRING",
            "enum": ["left", "across", "right", "unknown"],
        },
    },
    "required": ["type", "tiles"],
}

ACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "type": {
            "type": "STRING",
            "enum": [
                "chii", "pon", "kan",
                "riichi", "tsumo", "ron",
                "skip", "kyushukyuhai", "discard",
            ],
        },
        "maka_rating": {"type": "NUMBER"},
    },
    "required": ["type"],
}

MAKA_RATING_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "tile": TILE_SCHEMA,
        "rating": {"type": "NUMBER"},
        "is_selected": {"type": "BOOLEAN"},
    },
    "required": ["tile", "rating"],
}

PLAYER_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "seat": {"type": "INTEGER"},
        "name": {"type": "STRING"},
        "score": {"type": "INTEGER"},
        "seat_wind": {
            "type": "STRING",
            "enum": [
                "east", "south", "west", "north", "unknown",
            ],
        },
        "is_riichi": {"type": "BOOLEAN"},
        "is_dealer": {"type": "BOOLEAN"},
        "hand": {
            "type": "ARRAY",
            "items": TILE_SCHEMA,
        },
        "drawn_tile": TILE_SCHEMA,
        "discards": {
            "type": "ARRAY",
            "items": DISCARD_SCHEMA,
        },
        "calls": {
            "type": "ARRAY",
            "items": CALL_SCHEMA,
        },
    },
    "required": ["seat"],
}

# Gemini-compatible response schema (no $ref, no nullable unions,
# enum values are all strings, types are uppercase)
GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "match": {
            "type": "OBJECT",
            "properties": {
                "player_count": {
                    "type": "INTEGER",
                    "description": "3 or 4",
                },
                "mode": {
                    "type": "STRING",
                    "enum": ["east", "south"],
                },
                "room": {"type": "STRING"},
            },
            "required": ["player_count", "mode"],
        },
        "round": {
            "type": "OBJECT",
            "properties": {
                "wind": {
                    "type": "STRING",
                    "enum": [
                        "east", "south", "west", "north",
                    ],
                },
                "number": {"type": "INTEGER"},
                "repeat": {"type": "INTEGER"},
                "riichi_bets": {"type": "INTEGER"},
                "tiles_remaining": {"type": "INTEGER"},
                "turn": {"type": "INTEGER"},
            },
            "required": ["wind", "number"],
        },
        "dora_indicators": {
            "type": "ARRAY",
            "items": TILE_SCHEMA,
        },
        "players": {
            "type": "ARRAY",
            "items": PLAYER_SCHEMA,
        },
        "active_player_seat": {"type": "INTEGER"},
        "pending_action": {
            "type": "OBJECT",
            "properties": {
                "available_actions": {
                    "type": "ARRAY",
                    "items": ACTION_SCHEMA,
                },
            },
        },
        "maka_ratings": {
            "type": "OBJECT",
            "properties": {
                "ratings": {
                    "type": "ARRAY",
                    "items": MAKA_RATING_SCHEMA,
                },
            },
        },
    },
    "required": ["match", "round", "players"],
}


def run_gemini(
    client: genai.Client, image_path: Path, full_schema: dict
) -> dict:
    """Send an image to Gemini Flash and parse the response."""
    prompt = PROMPT_TEMPLATE.format(
        schema=json.dumps(full_schema, indent=2)
    )

    print(f"\n{'='*60}")
    print(f"Processing: {image_path.name}")
    print(f"{'='*60}")

    img_bytes = image_path.read_bytes()
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[
            prompt,
            types.Part.from_bytes(
                data=img_bytes,
                mime_type="image/png",
            ),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GEMINI_RESPONSE_SCHEMA,
        ),
    )
    raw = response.text.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        print(f"Raw output:\n{raw[:2000]}")
        return {}


def print_summary(data: dict, image_name: str):
    """Print a human-readable summary of extracted game state."""
    if not data:
        print("  No data extracted.")
        return

    m = data.get("match", {})
    r = data.get("round", {})
    print(f"\n--- {image_name} Summary ---")
    print(
        f"Match: {m.get('player_count', '?')}P "
        f"{m.get('mode', '?')} "
        f"({m.get('room', 'unknown')} room)"
    )
    print(
        f"Round: {r.get('wind', '?')} {r.get('number', '?')} "
        f"(repeat={r.get('repeat', '?')}, "
        f"riichi_bets={r.get('riichi_bets', '?')}, "
        f"tiles_left={r.get('tiles_remaining', '?')})"
    )

    dora = data.get("dora_indicators", [])
    if dora:
        print(f"Dora indicators: {' '.join(dora)}")

    for p in data.get("players", []):
        seat = p.get("seat", "?")
        name = p.get("name", "?")
        score = p.get("score", "?")
        wind = p.get("seat_wind", "?")
        riichi = " [RIICHI]" if p.get("is_riichi") else ""
        dealer = " [DEALER]" if p.get("is_dealer") else ""
        hand = p.get("hand")
        drawn = p.get("drawn_tile")
        calls = p.get("calls", [])

        print(
            f"\n  Player {seat} ({name}) - {wind} "
            f"- {score} pts{riichi}{dealer}"
        )
        if hand is not None:
            hand_str = " ".join(hand)
            if drawn:
                hand_str += f" | {drawn}"
            print(f"    Hand: {hand_str}")
        if calls:
            for c in calls:
                ctype = c.get("type", "?")
                ctiles = " ".join(c.get("tiles", []))
                print(f"    Call: {ctype} [{ctiles}]")
        discards = p.get("discards", [])
        if discards:
            dtiles = []
            for d in discards:
                t = d.get("tile", "?")
                if d.get("is_riichi_declaration"):
                    t = f">{t}<"
                if d.get("was_called"):
                    t = f"({t})"
                dtiles.append(t)
            print(f"    Discards: {' '.join(dtiles)}")

    action = data.get("pending_action")
    if action:
        acts = action.get("available_actions", [])
        act_strs = []
        for a in acts:
            s = a["type"]
            if a.get("maka_rating") is not None:
                s += f"({a['maka_rating']})"
            act_strs.append(s)
        print(f"\n  Pending actions: {', '.join(act_strs)}")

    maka = data.get("maka_ratings")
    if maka:
        ratings = maka.get("ratings", [])
        if ratings:
            print("\n  Maka ratings:")
            for mr in ratings:
                sel = (
                    " <-- SELECTED"
                    if mr.get("is_selected") else ""
                )
                print(
                    f"    {mr['tile']}: {mr['rating']}{sel}"
                )


def main():
    # Client auto-picks up GEMINI_API_KEY from env
    client = genai.Client()
    full_schema = json.loads(SCHEMA_PATH.read_text())

    images = sys.argv[1:] if len(sys.argv) > 1 else [
        "IMG_0919.PNG", "IMG_0917.PNG"
    ]

    results = {}
    for img_name in images:
        img_path = SAMPLE_DIR / img_name
        if not img_path.exists():
            print(f"Image not found: {img_path}")
            continue

        data = run_gemini(client, img_path, full_schema)
        results[img_name] = data
        print_summary(data, img_name)

    # Save raw results
    out_path = Path(__file__).parent / "tmp~" / "gemini_results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False)
    )
    print(f"\nRaw results saved to: {out_path}")


if __name__ == "__main__":
    main()
