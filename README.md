# Mahjong Soul OCR

Extract structured game state from Mahjong Soul screenshots using a fast
two-model pipeline suitable for local and browser inference.

## Project Goal

- Input: single Mahjong Soul screenshot (any resolution)
- Output: schema-compliant JSON game state (`schema.json`)
- Runtime target: WebGPU-first inference with total latency under 500ms

## Stable Scope

Primary extraction scope:
- Player hands (`hand_bottom`, `hand_right`, `hand_top`, `hand_left`)
- Discards (`discard`)
- Called groups (`called`)

Lower-priority extras are listed in `Future Extensions`.

## Inference Contract

Pipeline shape:
1. Resize screenshot for detector input.
2. Detect tile regions.
3. Crop detected regions.
4. Batch-classify crops into tile identities.
5. Post-process by table position/orientation.
6. Emit schema-compliant JSON.

Core post-processing heuristics:
- Sort bottom hand by x-coordinate.
- Group discards into per-player ponds by spatial bands.
- Infer drawn tile as rightmost bottom-hand tile with spacing gap.
- Treat sideways discards in discard regions as riichi markers.

## Data And Label Reference

Useful long-term references for retraining/validation:

- `pjura/mahjong_souls_tiles`
  - Cropped Mahjong Soul tiles (base dataset)
  - Includes red fives that require corrected labeling
- `pjura/mahjong_board_states`
  - Can be reused for board-level validation tasks
- Local screenshot corpus (`sample-images/` and future captures)
  - Full-table examples for detector and end-to-end evaluation
- Auto-label bootstrap sources (Gemini / equivalent)
  - Practical starting point before human correction

## Repository Anchors

- `schema.json`: output contract
- `sample-images/`: local screenshot examples
- `test_gemini.py`: baseline reference script
- `.beads/`: execution plan and status tracking

Execution-oriented details are intentionally tracked in beads (epic:
`mahjsoul-ocr-r3e`) rather than duplicated in this README.

## Future Extensions

Potential additions after core pipeline is stable:

- Dora indicators
  - Detector class or fixed-region crop + classify
- Round info / scores / riichi sticks / repeat counters
  - OCR or small dedicated model for center UI
- Player names / avatars
  - Fixed-region OCR/cropping
- Maka AI ratings
  - Derive crop offsets from tile boxes, then OCR digits
- Action buttons (Pon/Chii/Kan/Ron/Skip)
  - Template matching or small classifier
- Match type text (room/mode)
  - Top-left OCR/template matching
