#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-generativeai>=0.8",
# ]
# ///
"""Test Mahjong Soul OCR using Gemini Flash 3.0."""

import json
import sys
from pathlib import Path

import google.generativeai as genai


SCHEMA_PATH = Path(__file__).parent / "schema.json"
SAMPLE_DIR = Path(__file__).parent / "sample-images"

PROMPT = """\
You are analyzing a Mahjong Soul (Majsoul) screenshot. Extract ALL \
visible game state into the JSON schema provided below.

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

Return ONLY valid JSON matching this schema (no markdown, no \
explanation):

{schema}
"""


def run_gemini(image_path: Path, schema: dict) -> dict:
    """Send an image to Gemini Flash and parse the response."""
    prompt = PROMPT.format(schema=json.dumps(schema, indent=2))

    model = genai.GenerativeModel("gemini-2.0-flash")

    img = genai.upload_file(str(image_path))

    print(f"\n{'='*60}")
    print(f"Processing: {image_path.name}")
    print(f"{'='*60}")

    response = model.generate_content([prompt, img])
    raw = response.text.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines)

    try:
        parsed = json.loads(raw)
        return parsed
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
                print(f"    {mr['tile']}: {mr['rating']}{sel}")


def main():
    schema = json.loads(SCHEMA_PATH.read_text())

    images = sys.argv[1:] if len(sys.argv) > 1 else [
        "IMG_0919.PNG", "IMG_0917.PNG"
    ]

    results = {}
    for img_name in images:
        img_path = SAMPLE_DIR / img_name
        if not img_path.exists():
            print(f"Image not found: {img_path}")
            continue

        data = run_gemini(img_path, schema)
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
