"""Tests for SignClassifier training, prediction, persistence, and end-to-end directory training."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from classifier import SignClassifier, load_classifier_if_available
from hand_tracking.features import FEATURE_VECTOR_SIZE, NUM_LANDMARKS, extract_feature_vector
from hand_tracking.types import FrameHandResult, HandDetection


def _make_synthetic_sign_dataset(
    class_names: tuple[str, ...] = ("A", "B", "C", "1"),
    samples_per_class: int = 12,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create realistic separable (21, 3) -> (63,) normalized hand landmark clusters."""
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    labels: list[int] = []

    for cls_idx, _ in enumerate(class_names):
        base_pose = rng.uniform(0.1, 0.9, size=(NUM_LANDMARKS, 3)).astype(np.float32)
        base_pose[0] = np.array([0.5, 0.7, 0.0], dtype=np.float32)

        for _ in range(samples_per_class):
            jitter = rng.normal(0.0, 0.015, size=(NUM_LANDMARKS, 3)).astype(np.float32)
            vec = extract_feature_vector(base_pose + jitter, handedness="Right")
            features.append(vec)
            labels.append(cls_idx)

    return (
        np.stack(features, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
        list(class_names),
    )


@pytest.mark.parametrize("model_type", ["svm", "rf", "mlp"])
def test_train_predict_and_save_load_roundtrip(model_type: str, tmp_path: Path) -> None:
    x, y, class_names = _make_synthetic_sign_dataset()

    clf = SignClassifier(model_type=model_type, random_state=42)
    report = clf.train(x, y, class_names=class_names, val_split=0.25)

    assert clf.is_trained
    assert report.num_samples == len(x)
    assert report.num_classes == len(class_names)
    assert report.class_names == class_names
    assert report.train_accuracy >= 0.95
    assert report.val_accuracy is not None and report.val_accuracy >= 0.90

    # Predictions match ground truth on training samples.
    pred = clf.predict(x[0])
    assert pred is not None
    assert pred.label == class_names[int(y[0])]
    assert 0.0 < pred.confidence <= 1.0

    # min_confidence threshold filters low-confidence predictions.
    assert clf.predict(x[0], min_confidence=1.01) is None

    # Save and reload produces identical predictions.
    model_file = tmp_path / f"sign_{model_type}.joblib"
    saved_path = clf.save(model_file)
    assert saved_path.is_file()

    reloaded = SignClassifier.load(saved_path)
    assert reloaded.is_trained
    assert reloaded.class_names == class_names
    pred_reloaded = reloaded.predict(x[-1])
    pred_orig = clf.predict(x[-1])
    assert pred_reloaded is not None and pred_orig is not None
    assert pred_reloaded.label == pred_orig.label
    assert np.isclose(pred_reloaded.confidence, pred_orig.confidence, atol=1e-6)


def test_train_accepts_string_labels_directly() -> None:
    x, y, class_names = _make_synthetic_sign_dataset(class_names=("L", "O"), samples_per_class=10)
    str_labels = [class_names[int(idx)] for idx in y]

    clf = SignClassifier(model_type="svm")
    report = clf.train(x, str_labels)

    assert report.class_names == ["L", "O"]
    pred = clf.predict(x[0])
    assert pred is not None and pred.label == "L"


def test_train_validation_errors() -> None:
    clf = SignClassifier()

    with pytest.raises(ValueError, match="Expected features of shape"):
        clf.train(np.zeros((4, 10), dtype=np.float32), [0, 0, 1, 1])

    with pytest.raises(ValueError, match="at least 2 distinct sign classes"):
        clf.train(np.zeros((4, FEATURE_VECTOR_SIZE), dtype=np.float32), ["A", "A", "A", "A"])

    with pytest.raises(RuntimeError, match="Cannot save an untrained"):
        clf.save("unused.joblib")


class _ClusterStubDetector:
    """Maps image brightness bucket to a deterministic synthetic hand pose."""

    def __init__(self, poses_by_bucket: dict[int, np.ndarray]) -> None:
        self._poses = poses_by_bucket

    def detect_image(self, bgr_image: np.ndarray) -> FrameHandResult:
        height, width = bgr_image.shape[:2]
        mean_val = int(round(float(bgr_image.mean())))
        if mean_val < 10:
            return FrameHandResult(hands=[], timestamp_ms=0, image_width=width, image_height=height)

        bucket = min(self._poses.keys(), key=lambda b: abs(b - mean_val))
        raw = self._poses[bucket]
        vec = extract_feature_vector(raw, handedness="Right")
        hand = HandDetection(
            raw_landmarks=raw,
            world_landmarks=raw,
            feature_vector=vec,
            handedness="Right",
            confidence=0.97,
        )
        return FrameHandResult(hands=[hand], timestamp_ms=0, image_width=width, image_height=height)


def _write_solid_png(path: Path, value: int) -> None:
    img = np.full((32, 32, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def test_train_from_directory_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    pose_a = rng.uniform(0.1, 0.9, size=(NUM_LANDMARKS, 3)).astype(np.float32)
    pose_b = rng.uniform(0.1, 0.9, size=(NUM_LANDMARKS, 3)).astype(np.float32)
    pose_a[0] = [0.5, 0.7, 0.0]
    pose_b[0] = [0.5, 0.7, 0.0]

    raw_dir = tmp_path / "raw"
    for i in range(10):
        _write_solid_png(raw_dir / "A" / f"a_{i}.png", 80)
        _write_solid_png(raw_dir / "B" / f"b_{i}.png", 200)
    # Add one blank image with no hand to ensure skipped_images is tracked.
    _write_solid_png(raw_dir / "A" / "a_bad.png", 0)

    stub_detector = _ClusterStubDetector({80: pose_a, 200: pose_b})
    dataset_npz = tmp_path / "landmarks.npz"

    clf = SignClassifier(model_type="svm")
    report = clf.train_from_directory(
        dataset_dir=raw_dir,
        save_dataset_path=dataset_npz,
        detector=stub_detector,
    )

    assert dataset_npz.is_file()
    assert report.num_samples == 20
    assert report.skipped_images == 1
    assert report.class_names == ["A", "B"]
    assert report.train_accuracy == 1.0
    assert report.val_accuracy == 1.0

    # Verify prediction on pose A.
    vec_a = extract_feature_vector(pose_a, handedness="Right")
    pred = clf.predict(vec_a)
    assert pred is not None and pred.label == "A"

    # Verify load_classifier_if_available loads explicit saved path.
    saved = clf.save(tmp_path / "model.joblib")
    loaded = load_classifier_if_available(saved)
    assert loaded.is_trained
    loaded_pred = loaded.predict(vec_a)
    assert loaded_pred is not None and loaded_pred.label == "A"
