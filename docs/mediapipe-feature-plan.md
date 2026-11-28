# MediaPipe Integration — Feature Plan

## Overview

Integrate Google's **MediaPipe Tasks Vision API (`HandLandmarker`)** into `Projekt-na-MLA` to detect hands from static photos, video files, and a live webcam feed, outputting both **raw landmarks** (for debug visualization / future UI) and **position- and scale-invariant feature vectors** (ready for a static sign language classifier targeting alphabet letters and numbers).

- **Target domain**: Static signs only (alphabet signs and numbers, excluding dynamic/moving signs).
- **In scope**: MediaPipe hand detection, landmark normalization, lightweight threaded webcam capture, image/video loaders, batch photo-dataset landmark extraction, decoupled OpenCV debug preview, VS Code run/debug project setup, and cleanup of the existing prototype files.
- **Out of scope**: Final UI and ML classifier training (a clean `classifier.py` interface is prepared for the next milestone).

---

## Architecture & File Layout

```text
Projekt-na-MLA/
├── pyproject.toml                # Python project metadata & tool configuration
├── main.py                       # CLI entry point: live webcam preview & dataset extraction
├── classifier.py                 # Cleaned-up classifier stub consuming 63-float feature vectors
├── requirements.txt              # Project dependencies
├── .gitignore                    # Ignores .venv, caches, downloaded .task models, output videos
├── .vscode/
│   ├── settings.json             # Pins .venv Python interpreter & pytest integration
│   ├── launch.json               # F5 Run & Debug configurations for VS Code
│   ├── tasks.json                # Build/test/setup tasks in VS Code
│   └── extensions.json           # Recommended Python extensions
├── docs/
│   └── mediapipe-feature-plan.md # This feature plan (reference document)
├── models/
│   └── hand_landmarker.task      # Pre-trained MediaPipe model bundle (~7.5 MB, auto-downloaded)
├── hand_tracking/
│   ├── __init__.py               # Public package API
│   ├── types.py                  # Typed dataclasses for detections & frame results
│   ├── model_loader.py           # Locates or downloads hand_landmarker.task
│   ├── detector.py               # MediaPipe HandLandmarker wrapper (IMAGE / VIDEO modes)
│   ├── features.py               # Wrist-relative, scale-normalized feature vector extraction
│   ├── sources.py                # Image loader, video file loader, & threaded webcam stream
│   ├── visualizer.py             # Decoupled OpenCV debug overlay (21 landmarks + skeleton + FPS)
│   └── dataset.py                # Batch photo folder -> MediaPipe IMAGE -> .npz/.csv dataset
└── tests/
    └── test_features.py          # Unit tests for normalization, mirroring, and edge cases
```

---

## Component Design

### 1. Data Structures (`hand_tracking/types.py`)

- **`HandDetection`**:
  - `raw_landmarks`: `np.ndarray` of shape `(21, 3)` — image-normalized `(x, y, z)` in `[0, 1]` for drawing/UI.
  - `world_landmarks`: `np.ndarray` of shape `(21, 3)` — MediaPipe 3D metric coordinates (in meters).
  - `feature_vector`: `np.ndarray` of shape `(63,)` (`float32`) — normalized vector ready for ML.
  - `handedness`: `"Left"` or `"Right"`.
  - `confidence`: `float` — handedness classification score.
- **`FrameHandResult`**:
  - `hands`: `list[HandDetection]`
  - `timestamp_ms`: `int`
  - `image_width`: `int`, `image_height`: `int`

### 2. Feature Extraction & Normalization (`hand_tracking/features.py`)

Converts raw 21 landmarks into a consistent 63-value vector for static sign classification:

1. **Translation invariance**: Subtract the wrist landmark (`landmarks[0]`) from all 21 points so hand position on screen does not affect predictions.
2. **Handedness canonicalization (`mirror_left_hand=True` by default)**: Flip the x-axis (`pts[:, 0] *= -1`) when MediaPipe reports `"Left"` so a classifier trained on one hand generalizes to both hands.
3. **Scale invariance**: Divide all coordinates by the maximum Euclidean distance from the wrist (with a `1e-6` epsilon guard), mapping coordinates cleanly into `[-1, 1]` regardless of distance to the camera.
4. **Flatten**: Return a contiguous `(63,)` `float32` array.

### 3. MediaPipe Detector (`hand_tracking/detector.py` & `model_loader.py`)

- Wraps `mediapipe.tasks.python.vision.HandLandmarker` using a context manager (`with HandDetector(...) as detector:`).
- Automatically converts OpenCV `BGR` frames to `RGB` and constructs `mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)`.
- Supports:
  - **`IMAGE`** (`detect_image(bgr_frame)`): For independent training photos.
  - **`VIDEO`** (`detect_video_frame(bgr_frame, timestamp_ms)`): For video files and live webcam loops, preserving MediaPipe's cross-frame tracking speedup with guaranteed monotonic timestamps.
- Defaults to `num_hands=1` (configurable via constructor).
- `model_loader.py` locates `models/hand_landmarker.task` and downloads it from Google's official MediaPipe bucket if missing.

### 4. Lightweight Threaded Capture & Media Sources (`hand_tracking/sources.py`)

- **`load_image(path)`**: Loads an image file with clear validation errors.
- **`iter_video_frames(path)`**: Generator yielding `(frame, timestamp_ms)` from a video file.
- **`ThreadedCameraStream`**:
  - Background daemon thread reads `cv2.VideoCapture` into a thread-safe latest-frame buffer (drops stale frames to avoid latency buildup).
  - Controlled via `threading.Event` and context-manager cleanup.
  - Optional horizontal mirror (`mirror=True`) and optional recording (`record_path=None`).

### 5. Batch Photo Dataset Extraction (`hand_tracking/dataset.py`)

- Scans `<dataset_root>/<sign_label>/*.{jpg,jpeg,png,bmp,webp}` using `HandDetector(mode="IMAGE")`.
- Exports `(X, y, class_names)` to `.npz` and/or `.csv`.
- Reports per-class detection counts and skipped/no-hand images.

### 6. Decoupled Debug Visualizer (`hand_tracking/visualizer.py`)

- Renders 21 landmarks, hand skeleton connections, handedness, confidence, and FPS onto OpenCV frames.
- Fully decoupled from detection and capture so a future UI can replace it cleanly.

---

## Verification Plan

1. **Unit tests (`pytest`)**:
   - Translation invariance, scale invariance, left-hand mirroring equivalence, degenerate zero-landmark safety, and dataset extraction pipeline test.
2. **MediaPipe integration smoke test**:
   - Download `hand_landmarker.task` and verify `HandDetector` runs in `IMAGE` and `VIDEO` modes without errors.
3. **Manual live webcam check**:
   - Press `F5` in VS Code (`Run Live Hand Tracking`) or run `python main.py live` to verify live tracking and `q` to exit.
