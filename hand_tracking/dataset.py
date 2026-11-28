"""Batch extraction of normalized hand landmark vectors from labeled sign photo folders."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .detector import HandDetector
from .features import FEATURE_VECTOR_SIZE
from .sources import load_image
from .types import FrameHandResult

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageHandDetector(Protocol):
    """Minimal protocol needed by dataset extraction (also simplifies testing)."""

    def detect_image(self, bgr_image: np.ndarray) -> FrameHandResult: ...


@dataclass(slots=True)
class DatasetExtractionReport:
    """Summary of a batch dataset extraction run."""

    total_images: int
    extracted_count: int
    skipped_count: int
    per_class_counts: dict[str, int] = field(default_factory=dict)
    skipped_files: list[str] = field(default_factory=list)
    output_path: Path | None = None


def extract_landmarks_from_directory(
    input_dir: str | Path,
    output_path: str | Path,
    model_path: str | Path | None = None,
    mirror_left_hand: bool = True,
    min_detection_confidence: float = 0.5,
    detector: ImageHandDetector | None = None,
) -> DatasetExtractionReport:
    """Extract normalized 63-float landmark vectors from `<input_dir>/<label>/*.jpg`.

    Output format is determined by `output_path` extension:
      - `.npz` (default): saves `X` (N, 63), `y` (N,), `class_names` (C,), `labels` (N,)
      - `.csv`: saves columns `label, handedness, confidence, f0..f62`
    """
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(
            f"No class subdirectories found in '{root}'. "
            "Expected structure: <input_dir>/<sign_label>/*.jpg"
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    features: list[np.ndarray] = []
    labels: list[str] = []
    handedness_list: list[str] = []
    confidences: list[float] = []
    per_class_counts: dict[str, int] = {d.name: 0 for d in class_dirs}
    skipped_files: list[str] = []
    total_images = 0

    own_detector: HandDetector | None = None
    active_detector: ImageHandDetector
    if detector is not None:
        active_detector = detector
    else:
        own_detector = HandDetector(
            model_path=model_path,
            mode="IMAGE",
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            mirror_left_hand=mirror_left_hand,
        )
        active_detector = own_detector

    try:
        for class_dir in class_dirs:
            label = class_dir.name
            image_paths = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

            for img_path in image_paths:
                total_images += 1
                try:
                    image = load_image(img_path)
                    result = active_detector.detect_image(image)
                except Exception:
                    skipped_files.append(str(img_path))
                    continue

                hand = result.primary_hand
                if hand is None:
                    skipped_files.append(str(img_path))
                    continue

                features.append(hand.feature_vector)
                labels.append(label)
                handedness_list.append(hand.handedness)
                confidences.append(hand.confidence)
                per_class_counts[label] += 1
    finally:
        if own_detector is not None:
            own_detector.close()

    class_names = [d.name for d in class_dirs]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    if out_path.suffix.lower() == ".csv":
        _save_csv(out_path, features, labels, handedness_list, confidences)
    else:
        _save_npz(out_path, features, labels, class_names, class_to_idx)

    return DatasetExtractionReport(
        total_images=total_images,
        extracted_count=len(features),
        skipped_count=len(skipped_files),
        per_class_counts=per_class_counts,
        skipped_files=skipped_files,
        output_path=out_path,
    )


def _save_npz(
    output_path: Path,
    features: list[np.ndarray],
    labels: list[str],
    class_names: list[str],
    class_to_idx: dict[str, int],
) -> None:
    if features:
        x_arr = np.stack(features, axis=0).astype(np.float32)
    else:
        x_arr = np.empty((0, FEATURE_VECTOR_SIZE), dtype=np.float32)

    y_arr = np.array([class_to_idx[lbl] for lbl in labels], dtype=np.int64)
    np.savez(
        output_path,
        X=x_arr,
        y=y_arr,
        class_names=np.array(class_names),
        labels=np.array(labels),
    )


def _save_csv(
    output_path: Path,
    features: list[np.ndarray],
    labels: list[str],
    handedness_list: list[str],
    confidences: list[float],
) -> None:
    header = ["label", "handedness", "confidence"] + [
        f"f{i}" for i in range(FEATURE_VECTOR_SIZE)
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for vec, lbl, hand, conf in zip(features, labels, handedness_list, confidences):
            writer.writerow([lbl, hand, f"{conf:.4f}", *(f"{v:.6f}" for v in vec)])
