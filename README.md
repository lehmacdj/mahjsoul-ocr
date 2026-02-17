# Mahjong Soul Tile OCR: Training Plan

## Context

We want to extract structured game state from Mahjong Soul screenshots,
runnable locally or in-browser via WebGPU (< 500ms latency budget).
Gemini 3 Flash works well zero-shot but is too slow/expensive for
free web deployment. We need two custom models:

1. **Detector** (YOLO) - locate tile regions in full screenshots
2. **Classifier** (lightweight CNN) - identify each cropped tile

An existing HuggingFace model (`pjura/mahjong_soul_vision`, ViT-Base,
Apache 2.0) was trained on Mahjong Soul tiles with 99.67% accuracy on
34 classes. Its dataset (`pjura/mahjong_souls_tiles`, 1,977 images)
is directly reusable. Red fives exist in the dataset but are mislabeled
as ordinary fives — we need to relabel them and add 3 new classes.

## Scope

**This plan covers (top priority):** Detecting and classifying tiles
in hands (bottom/left/right/across, varying orientation and visibility),
discards (per-player ponds), and called tile groups.

Lower-priority items (dora indicators, round info, scores, UI elements)
are discussed in Appendix B.

---

## Phase 1: Dataset Curation

### 1a. Relabel pjura/mahjong_souls_tiles for red fives

The existing dataset has 1,977 cropped tile images across 34 classes.
Red fives (0m/0p/0s) are present but labeled as 5n/5p/5b. We need to:

1. Download the dataset from HuggingFace
2. Write a script to display all images labeled `5n`, `5p`, `5b`
3. Manually relabel red fives (they have a distinctive red tint/dot) —
   expect ~20-60 images to relabel across the three suits
4. Add classes `0n` (red 5 characters), `0p` (red 5 circles),
   `0b` (red 5 bamboo) → 37 total classes
5. Push the corrected dataset (or keep local)

### 1b. Generate detector training data from existing screenshots

We have ~70 Mahjong Soul screenshots. For the detector we need
bounding box annotations for these region classes:

- `hand_bottom` — tiles in the bottom player's hand (face up, large)
- `hand_right` — tiles in right player's hand (rotated 90° CW,
  may be face-down)
- `hand_top` — tiles in top player's hand (rotated 180°, may be
  face-down)
- `hand_left` — tiles in left player's hand (rotated 90° CCW,
  may be face-down)
- `discard` — tiles in any discard pond (face up, medium, may be
  sideways for riichi)
- `called` — tiles in called/melded groups (face up, various
  orientations near table edges)

**Labeling pipeline:**

1. Use Gemini 2.5 Flash bounding box API to auto-annotate all 70
   screenshots with tile regions + class labels
2. Convert Gemini output to YOLO format (class x_center y_center
   width height, normalized)
3. Human review/correction in Label Studio or Roboflow (free tier)
4. Apply augmentations during training: mosaic, color jitter,
   JPEG compression simulation, brightness/contrast

**Expected volume:** ~70 images × ~40 tiles/image = ~2,800 box
annotations. With augmentation this should be sufficient for an
initial detector. We iterate and add more if accuracy is poor.

### 1c. Generate classifier training data from detector crops

Once the detector produces bounding boxes (even from Gemini
auto-labels before training), crop each tile region and label it
with the tile identity:

1. Use Gemini to label each crop with tile identity (it already
   does this well zero-shot)
2. Merge with the relabeled pjura dataset
3. Human review a random sample for quality

**Expected volume:** ~2,800 crops from our screenshots + 1,977
from pjura = ~4,777 labeled tile crops across 37 classes
(~129/class average). This is sufficient for fine-tuning a
pretrained classifier.

---

## Phase 2: Detector Training (YOLOv11)

### Model choice: YOLOv11n (nano)

- 2.6M params, ~5-6 MB ONNX
- Pretrained on COCO, fine-tuned on our data
- 6 detection classes (hand_bottom, hand_right, hand_top,
  hand_left, discard, called)
- Input: 640×640 (YOLO default)

### Training setup

```
Framework: ultralytics (pip install ultralytics)
Device: MPS (M1 Max) with PYTORCH_ENABLE_MPS_FALLBACK=1
Fallback: Google Colab T4 if MPS is too slow/buggy
```

### Dataset format

```
data/
  detector/
    images/
      train/    # ~56 images (80%)
      val/      # ~14 images (20%)
    labels/
      train/    # YOLO format .txt per image
      val/
    data.yaml   # class names, paths
```

### Training script outline

```python
from ultralytics import YOLO
model = YOLO("yolo11n.pt")  # pretrained COCO
model.train(
    data="data/detector/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device="mps",
)
```

### Export

```python
model.export(format="onnx", opset=12, dynamic=True)
# → ~5-6 MB ONNX file
```

### Success criteria

- mAP@0.5 > 0.85 on val set
- Visually inspect detections on 10 held-out screenshots

---

## Phase 3: Classifier Training (MobileNetV4-Small)

### Model choice: MobileNetV4-Small

- ~3.4M params, ~4 MB ONNX
- Pretrained on ImageNet-1K via timm
- Fine-tuned for 37-class tile classification
- Input: 96×96 (tiles are small, 224 is wasteful)

### Why not reuse pjura's ViT-Base?

- 86M params / 343 MB is too large for browser deployment
  (need to run it ~40 times per screenshot, once per tile)
- MobileNetV4-Small achieves comparable accuracy on this
  easy classification task at 1/25th the size
- We reuse pjura's **dataset**, not the model weights

### Dataset format

```
data/
  classifier/
    train/
      1m/ 2m/ ... 9m/ 0m/   # man/characters + red 5
      1p/ 2p/ ... 9p/ 0p/   # pin/circles + red 5
      1b/ 2b/ ... 9b/ 0b/   # bamboo + red 5
      1z/ 2z/ ... 7z/       # honors
      face_down/             # back of tile
    val/
      ... (same structure)
```

### Training script outline

```python
import timm
model = timm.create_model(
    "mobilenetv4_conv_small.e2400_r224_in1k",
    pretrained=True,
    num_classes=38,  # 37 tiles + face_down
)
# Standard PyTorch training loop with:
# - AdamW, lr=1e-3 with cosine decay
# - Augmentations: rotation ±15°, color jitter,
#   JPEG compression, random crop/resize
# - 50 epochs, batch_size=64
```

### Export

```python
import torch
dummy = torch.randn(1, 3, 96, 96)
torch.onnx.export(model, dummy, "classifier.onnx",
                  opset_version=12,
                  dynamic_axes={"input": {0: "batch"}})
# → ~4 MB ONNX file
```

### Success criteria

- Top-1 accuracy > 98% on val set
- Specifically validate red five vs normal five accuracy
- Test on crops from multiple device resolutions

---

## Phase 4: Browser Integration Pipeline

### Inference flow

```
Screenshot (any resolution)
  → resize to 640×640
  → YOLOv11n detector (~10-15ms WebGPU)
  → crop each detected tile region
  → batch resize to 96×96
  → MobileNetV4-Small classifier (~5-20ms WebGPU for batch of 40)
  → post-processing: sort by position, group by player/region
  → JSON game state
```

### Runtime: ONNX Runtime Web

- WebGPU backend (Chrome 113+, Safari 26+, Firefox 141+)
- WASM fallback for older browsers
- Both models cached in IndexedDB after first download
- Total model payload: ~10 MB

### Post-processing heuristics

- Sort bottom hand tiles by x-coordinate (left to right)
- Group discards into per-player ponds by y-coordinate bands
- Identify the drawn tile as the rightmost bottom hand tile
  with a gap from the rest
- Detect sideways discards (wider-than-tall bounding box in
  discard region) as riichi declarations

### Expected total latency: 30-80ms per screenshot

Well within the 500ms budget.

---

## Phase 5: Iteration

If accuracy is insufficient after initial training:

1. **More data:** Screenshot additional game states, label with
   Gemini, human-correct
2. **Hard examples:** Collect failure cases, add to training set
3. **Model size up:** Move detector to YOLOv11s (~18 MB) or
   classifier to MobileNetV4-Medium if accuracy needs it
4. **Resolution up:** If small tiles (wall, far-player) are
   missed, increase YOLO input to 1280×1280

---

## File Structure

```
mahjsoul-ocr/
  schema.json              # existing — game state JSON schema
  test_gemini.py           # existing — Gemini baseline test
  .env                     # existing — API keys
  .gitignore               # existing
  scripts/
    relabel_red_fives.py   # Phase 1a: fix pjura dataset
    annotate_detector.py   # Phase 1b: Gemini auto-annotation
    crop_tiles.py          # Phase 1c: crop + label tiles
    train_detector.py      # Phase 2: YOLO training
    train_classifier.py    # Phase 3: MobileNetV4 training
    export_onnx.py         # Phase 2-3: ONNX export
    evaluate.py            # end-to-end eval on test images
  data/
    detector/              # YOLO format annotations
    classifier/            # image folder format
    raw/                   # downloaded pjura dataset
  models/                  # trained model checkpoints + ONNX
  tmp~/                    # scratch / Gemini results
```

---

## Appendix A: Data Sources Reference

| Source | Contents | Volume | Notes |
|--------|----------|--------|-------|
| `pjura/mahjong_souls_tiles` | Cropped Mahjong Soul tile images, 34 classes | 1,977 images | Need to relabel red fives → 37 classes |
| `pjura/mahjong_board_states` | Board state data for discard prediction | varies | May be useful for post-processing validation |
| Our sample screenshots | Full Mahjong Soul screenshots (iPhone) | ~70 images | Need bounding box + tile identity labels |
| Gemini auto-labels | Bounding boxes + tile IDs from Gemini Flash | generated | Bootstrap for human review |
| Synthetic augmentation | Rotated/compressed/jittered variants | 5-10x multiplier | Applied during training |

### Useful tools for labeling

- **Roboflow** (free tier): Web-based annotation, YOLO export,
  augmentation pipeline, dataset versioning
- **Label Studio** (open source): Self-hosted, more flexible,
  supports pre-annotations from model predictions
- **Gemini bounding box API**: Zero-shot region detection for
  bootstrapping annotations
- **Autodistill + Grounding DINO**: Can detect "mahjong tile"
  regions zero-shot as another bootstrap option

---

## Appendix B: Lower-Priority Game State Elements

These are not covered in the training plan above but are worth
noting for future phases.

### Dora indicators

Dora indicator tiles sit on top of the center wall. They are
standard tiles but smaller and in a fixed position. Options:

- **Detector approach:** Add a `dora_indicator` class to the YOLO
  detector. The classifier already handles tile identification.
- **Heuristic approach:** Dora indicators are always in the center
  of the screen, in a fixed relative position. A simple crop +
  classify might suffice without detection.

### Round info / scores / riichi sticks / repeat counters

These are text/numbers overlaid on the center UI. Options:

- **OCR approach:** Use Tesseract.js or a small digit classifier
  for the numbers. The layout is fixed enough that template
  matching or fixed-region crops could work.
- **Gemini fallback:** For non-real-time use, call Gemini for
  just the center UI region (cheap, fast for a small crop).
- **Dedicated small model:** Train a tiny CNN to read the center
  display as a structured output (round wind, number, scores×4).

### Player names / avatars

Fixed positions relative to each seat. Can be extracted by
cropping known regions and running OCR (for names) or ignored
(for avatars).

### Maka AI ratings

Small floating numbers near tiles. These are hard for detection
models because they're small text overlaid on complex backgrounds.
Best approach is likely:

- Detect the "Maka ON" indicator to know if ratings are active
- Use the tile positions from detection + a small offset to crop
  the rating region
- OCR the rating number with a digit classifier

### Action buttons (Pon/Chii/Kan/Ron/Skip)

Large, high-contrast buttons at bottom-right. Template matching
or a simple classifier would work. The Maka ratings on these
buttons are the associated numbers.

### Match type

"Silver Room · 4-Player East" text in top-left corner. Simple
OCR or template matching against known room/mode strings.
