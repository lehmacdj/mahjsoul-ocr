# Plan

Open work, exported from the beads issue tracker. IDs are the old issue IDs. Closed issues are in the repository history.

## r3e: Mahjong Soul OCR end-to-end training and deployment plan

Track execution of README.md training plan across dataset curation, model training, browser integration, and iteration.

## r3e.2: Phase 1: Dataset curation

Part of: r3e.

Dataset curation for training: relabel red fives, generate detector annotations, and produce classifier crops merged with pjura data.

Acceptance criteria: Red fives relabeled into 0m/0p/0s (37 tile classes); detector labels exist for hand_bottom/hand_right/hand_top/hand_left/discard/called in YOLO format; annotations are human-reviewed; classifier crop dataset is merged and spot-checked.

## r3e.2.4: Generate and QA classifier crops

Part of: r3e.2. Blocked by: dzn.

Create scripts/crop_tiles.py, auto-label with Gemini, merge with pjura tiles, and sample-QA labels.

## r3e.3: Phase 2: Train YOLOv11n detector

Part of: r3e. Blocked by: r3e.2.

Train YOLOv11n detector on curated annotations and export ONNX artifact.

Acceptance criteria: Detector val mAP@0.5 > 0.85; detections visually validated on held-out screenshots; ONNX export produced with dynamic input and stored in models/.

## r3e.3.1: Train YOLOv11n on MPS/Colab fallback

Part of: r3e.3. Blocked by: dzn.

Implement scripts/train_detector.py and train detector with augmentations.

## r3e.3.2: Evaluate detector quality gates

Part of: r3e.3. Blocked by: r3e.3.1.

Hit mAP@0.5 > 0.85 and run held-out visual inspection.

## r3e.3.3: Export detector ONNX artifact

Part of: r3e.3. Blocked by: r3e.3.2.

Export dynamic ONNX detector model and store in models/.

## r3e.4: Phase 3: Train MobileNetV4-Small classifier

Part of: r3e. Blocked by: r3e.2.

Train MobileNetV4-Small classifier (37 tiles + face_down) and export ONNX artifact.

Acceptance criteria: Top-1 val accuracy > 98%; red five vs normal five confusion explicitly validated; ONNX export produced with dynamic batch and stored in models/.

## r3e.4.1: Train MobileNetV4-Small classifier

Part of: r3e.4. Blocked by: r3e.2.4, eaz.

Implement scripts/train_classifier.py with 96x96 input and augmentations.

## r3e.4.2: Validate classifier accuracy with red-five checks

Part of: r3e.4. Blocked by: r3e.4.1.

Target >98% top-1 and specifically verify 0x vs 5x confusion.

## r3e.4.3: Export classifier ONNX artifact

Part of: r3e.4. Blocked by: r3e.4.2.

Export dynamic-batch ONNX classifier model and store in models/.

## r3e.5: Phase 4: Browser integration pipeline

Part of: r3e. Blocked by: r3e.3, r3e.4.

Integrate browser inference chain (detector -> classifier) and map detections to schema-compliant game state.

Acceptance criteria: ONNX Runtime Web pipeline runs detector then batched classifier; post-processing groups hands/discards/calls correctly; WebGPU-first with WASM fallback; target latency 30-80ms and hard budget <500ms.

## r3e.5.1: Build ONNX Runtime Web inference chain

Part of: r3e.5. Blocked by: r3e.3.3, r3e.4.3.

Wire detector->crop->batch classifier pipeline for screenshot input.

## r3e.5.2: Implement game-state post-processing heuristics

Part of: r3e.5. Blocked by: r3e.5.1.

Sort/group detections into hand/discard/called structures and output schema-compliant JSON.

## r3e.5.3: Measure latency and browser compatibility

Part of: r3e.5. Blocked by: r3e.5.2.

Verify WebGPU/WASM behavior and confirm <500ms budget with target 30-80ms.

## r3e.6: Phase 5: Iteration and hard-example loop

Part of: r3e. Blocked by: r3e.5.

Iteration loop for quality improvements using failure-driven data expansion and retraining.

Acceptance criteria: Failure cases are collected and added to training data; end-to-end eval script reports regression/improvement; documented escalation knobs include bigger detector/classifier and higher detector input resolution.

## r3e.6.1: Run end-to-end evaluation harness

Part of: r3e.6. Blocked by: r3e.5.3.

Implement scripts/evaluate.py for screenshot-level validation and error reporting.

## r3e.6.2: Execute hard-example retraining loop

Part of: r3e.6. Blocked by: r3e.6.1.

Collect failure cases, relabel, retrain, and consider YOLOv11s or higher input resolution when needed.

## r3e.7: Create post-implementation reference

Part of: r3e. Blocked by: r3e.6.

After implementation is complete, update README.md to reflect actual architecture, artifacts, runbooks, and operational references.

Acceptance criteria: README is concise, non-duplicative, and implementation-accurate; no phase-execution instructions remain; durable references for maintenance and future extensions are preserved.

## 3l8: Implement heuristic tile crop generation and QA artifacts

Part of: r3e.2.4. Blocked by: pbe.

Implement scripts/crop_tiles.py to convert region annotations into per-tile bounding boxes and crops, and emit debug overlays/contact sheets plus risk flags for likely cutoff/misaligned crops.

## dzn: Human-review detector labels in Label Studio/Roboflow

Part of: r3e.2.

Run scripts/annotate_detector.py on full screenshot set, import YOLO export from scripts/annotations_to_yolo.py into Label Studio/Roboflow, correct region boxes/classes, and finalize train/val split artifacts.

Notes: Label Studio setup assistance in progress: relaunching with explicit email credentials due login mismatch.

## eaz: Human-review tile bounding boxes and crop quality

Part of: r3e.2.4. Blocked by: 3l8.

Review generated per-tile bounding boxes/crops, correct bad splits (especially left/right hands), and sign off crop quality before classifier dataset merge.

## pbe: Design heuristic region-to-tile box strategy

Part of: r3e.2.4.

Define orientation-aware heuristics to split hand/discard/called region boxes into per-tile bounding boxes, including expected tile aspect ratio assumptions and failure modes for left/right player perspectives.
