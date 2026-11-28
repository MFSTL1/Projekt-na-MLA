# MediaPipe Integration & Sign Classifier Prototype — Implementation Summary

## Overview

Implemented end-to-end **MediaPipe Tasks Vision (`HandLandmarker`)** hand tracking, landmark feature normalization, batch photo dataset extraction, a static sign classifier prototype (`SignClassifier`), and a VS Code run/debug project setup for `Projekt-na-MLA`.

- **Scope**: Static sign language recognition (alphabet letters and numbers, excluding dynamic/motion signs).
- **UI**: Intentionally decoupled and out of scope for this milestone; detection and classification APIs return structured objects ready for any future UI framework.

---

## Project Structure

```text
Projekt-na-MLA/
├── pyproject.toml                        # Python project definition & pytest configuration
├── requirements.txt                      # Pinned project dependencies
├── main.py                               # CLI entry point (live, train, extract, download-model)
├── classifier.py                         # SignClassifier (train, predict, save, load)
├── .gitignore                            # Ignores .venv, caches, *.task models, videos, data/
├── .vscode/
│   ├── settings.json                     # Pins .venv Python interpreter & pytest integration
│   ├── launch.json                       # F5 Run & Debug configurations
│   ├── tasks.json                        # VS Code test & model download tasks
│   └── extensions.json                   # Recommended Python extensions
├── docs/
│   └── mediapipe-implementation-summary.md
├── models/
│   └── hand_landmarker.task              # Auto-downloaded MediaPipe model bundle (~7.5 MB, gitignored)
├── hand_tracking/
│   ├── __init__.py                       # Public package exports
│   ├── types.py                          # HandDetection & FrameHandResult dataclasses
│   ├── model_loader.py                   # Resolves or downloads hand_landmarker.task
│   ├── detector.py                       # MediaPipe HandLandmarker wrapper (IMAGE / VIDEO modes)
│   ├── features.py                       # Wrist-relative, scale-normalized (63,) vector extraction
│   ├── sources.py                        # Image loader, video frame iterator, ThreadedCameraStream
│   ├── visualizer.py                     # Decoupled OpenCV debug overlay (21 landmarks + skeleton + HUD)
│   └── dataset.py                        # Batch photo folder -> .npz / .csv landmark extractor
└── tests/
    ├── test_features.py                  # Feature normalization, dataset extraction, video & MediaPipe tests
    └── test_classifier.py                # Classifier training (svm/rf/mlp), persistence & end-to-end tests
```

---

## Key Changes Implemented

### 1. MediaPipe Hand Tracking (`hand_tracking/`)
- **Detector (`detector.py`, `model_loader.py`)**:
  - Uses the modern **MediaPipe Tasks Vision API** (`mediapipe.tasks.python.vision.HandLandmarker`, `mediapipe==1.2.3`) instead of deprecated `mp.solutions` or the heavier `HolisticLandmarker`.
  - Supports `IMAGE` mode (independent training photos) and `VIDEO` mode (video files and live webcam frames with monotonic timestamp enforcement).
  - Automatically downloads `models/hand_landmarker.task` (~7.46 MB) when missing.
- **Data Contract (`types.py`)**:
  - Each `HandDetection` exposes both **raw image-normalized landmarks** `(21, 3)` (for drawing/UI) and a **normalized feature vector** `(63,)` (`float32`, for ML), along with `world_landmarks`, `handedness` (`"Left"` / `"Right"`), and `confidence`.
- **Feature Normalization (`features.py`)**:
  - Translates coordinates relative to the wrist (landmark `0`) for screen-position invariance.
  - Mirrors X-coordinates for `"Left"` hands (`mirror_left_hand=True` by default) so one static classifier generalizes to both hands.
  - Divides by maximum Euclidean distance from the wrist for camera-distance/scale invariance.
- **Media Sources (`sources.py`)**:
  - `load_image()`: Windows Unicode-safe image loader (`np.fromfile` + `cv2.imdecode`).
  - `iter_video_frames()`: Video file generator yielding `(frame, timestamp_ms)` with guaranteed monotonic timestamps.
  - `ThreadedCameraStream`: Lightweight background daemon thread maintaining a latest-frame buffer (no queue lag) controlled via `threading.Event`. Defaults to unflipped frames (`mirror=False`) so handedness (`"Right"` / `"Left"`) matches real anatomy and training photos.
- **Debug Visualizer (`visualizer.py`)**:
  - Decoupled OpenCV overlay rendering the 21 hand landmarks, skeleton connections, handedness, FPS, and predicted sign.
  - Optional `mirror_preview=True` (`--mirror`) flips only the visual preview *after* MediaPipe runs, keeping handedness labels and on-screen text accurate and readable.
- **Batch Dataset Extraction (`dataset.py`)**:
  - Walks `<input_dir>/<sign_label>/*.{jpg,jpeg,png,bmp,webp}` in MediaPipe `IMAGE` mode.
  - Exports `(X, y, class_names, labels)` to `.npz` or `.csv` and reports per-class sample counts and skipped/no-hand images.

### 2. Static Sign Classifier Prototype (`classifier.py`)
- **`SignClassifier`** (with `klasyfikator` backwards-compatible alias):
  - Supports three `scikit-learn` architectures tailored for small-to-medium static datasets (~10+ photos/sign):
    - `svm` *(default)*: `StandardScaler` + calibrated RBF `SVC` (`CalibratedClassifierCV`).
    - `rf`: Balanced `RandomForestClassifier` (200 trees).
    - `mlp`: `StandardScaler` + 2-layer `MLPClassifier (128, 64)`.
  - **`train(features, labels, ...)`**: Accepts integer or string labels, runs a stratified validation split when enough samples exist, fits the final model on 100% of samples, and returns a `TrainingReport`.
  - **`train_from_directory(dataset_dir, ...)`**: End-to-end MediaPipe extraction + classifier training directly from labeled photo folders.
  - **`train_from_npz(npz_path)`**: Trains directly from a saved `.npz` landmark dataset.
  - **`predict(feature_vector, min_confidence=0.0)`**: Returns `SignPrediction(label, confidence)` or `None`.
  - **`save()` / `load()`**: Persists and loads trained models via `joblib` (default path: `models/sign_classifier.joblib`).

### 3. CLI Entry Point & VS Code Project Setup (`main.py`, `pyproject.toml`, `.vscode/`)
- **CLI subcommands (`main.py`)**:
  - `python main.py live [--video <file>] [--mirror] [--min-sign-confidence <float>] [--classifier <path>]` — live webcam or video file tracking; auto-loads `models/sign_classifier.joblib` when present.
  - `python main.py train --input <photo_dir_or_npz> [--output models/sign_classifier.joblib] [--model-type svm|rf|mlp] [--save-dataset data/landmarks.npz]` — extracts landmarks (if directory) and trains/saves the classifier.
  - `python main.py extract --input <photo_dir> --output <file.npz|file.csv>` — standalone landmark extraction.
  - `python main.py download-model` — downloads `models/hand_landmarker.task`.
- **VS Code IDE Setup (`.vscode/`)**:
  - Pins `.venv` as the workspace interpreter, configures `pytest` in Test Explorer, and provides `F5` launch configurations (`Run Live Hand Tracking`, `Train Sign Classifier`, `Extract Dataset Landmarks`, `Debug Pytest Tests`, `Debug Current Python File`).

### 4. Merge & Repository Hygiene
- Merged `main` (Teammate A's commits `2488e80` and `ad0d84e`) into `feature/mediapipe-support` (`8723841`), consolidated onto the single lightweight threaded capture + `--video` pipeline, and removed the unused 13.7 MB `holistic_landmarker.task` binary from Git tracking.
- Updated `.gitignore` to exclude `.venv/`, `__pycache__/`, `*.task`, `*.mp4`, and `data/`.

---

## Verification

- **Environment**: `.venv` (Python 3.14.4) with `mediapipe==1.2.3`, `opencv-python==5.1.0.95`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `joblib==1.6.0`, and `pytest==9.2.0`.
- **Automated Tests**: `pytest tests -v` — **16/16 passed** (zero warnings):
  - Feature translation invariance, scale invariance, left-hand mirroring equivalence, degenerate input handling, and feature packing.
  - Batch `.npz` and `.csv` dataset extraction with skipped-image reporting.
  - MediaPipe `HandLandmarker` real integration smoke test in both `IMAGE` and `VIDEO` modes (including duplicate timestamp monotonicity handling).
  - Video file iteration (`iter_video_frames`) with monotonic timestamps.
  - `SignClassifier` training, prediction, confidence thresholding, and `.joblib` save/load round-trips across `svm`, `rf`, and `mlp`, plus end-to-end `train_from_directory`.

---

## Next Steps (Once Sign Photos Are Available)

1. Place labeled sign photos into `data/raw/<sign_label>/*.jpg` (minimum ~10 varied photos per sign).
2. Run **Train Sign Classifier** (`F5` in VS Code) or `python main.py train --input data/raw --save-dataset data/landmarks.npz`.
3. Inspect skipped-image counts and validation accuracy; optionally compare `--model-type rf` and `--model-type mlp` on `data/landmarks.npz`.
4. Press **`F5`** (`Run Live Hand Tracking`) to verify real-time sign recognition on the webcam.
