"""Unit tests for hand landmark feature normalization, dataset extraction, and classifier contract."""

from __future__ import annotations

import csv
from pathlib import Path
import cv2
import numpy as np
import pytest

from classifier import SignClassifier
from hand_tracking.dataset import extract_landmarks_from_directory
from hand_tracking.features import (
    FEATURE_VECTOR_SIZE,
    NUM_LANDMARKS,
    extract_feature_vector,
    pack_frame_features,
)
from hand_tracking.types import FrameHandResult, HandDetection


def _make_sample_landmarks() -> np.ndarray:
    rng = np.random.default_rng(seed=42)
    pts = rng.uniform(0.2, 0.8, size=(NUM_LANDMARKS, 3)).astype(np.float32)
    pts[0] = np.array([0.5, 0.7, 0.0], dtype=np.float32)  # wrist
    return pts


def test_translation_invariance() -> None:
    pts = _make_sample_landmarks()
    shifted = pts + np.array([0.35, -0.22, 0.15], dtype=np.float32)

    vec_a = extract_feature_vector(pts, handedness="Right")
    vec_b = extract_feature_vector(shifted, handedness="Right")

    assert vec_a.shape == (FEATURE_VECTOR_SIZE,)
    assert vec_a.dtype == np.float32
    np.testing.assert_allclose(vec_a, vec_b, atol=1e-5)
    # Wrist landmark (first 3 floats) is always at the origin.
    np.testing.assert_allclose(vec_a[:3], [0.0, 0.0, 0.0], atol=1e-6)


def test_scale_invariance() -> None:
    pts = _make_sample_landmarks()
    wrist = pts[0]
    scaled = wrist + (pts - wrist) * 3.7

    vec_a = extract_feature_vector(pts, handedness="Right")
    vec_b = extract_feature_vector(scaled, handedness="Right")

    np.testing.assert_allclose(vec_a, vec_b, atol=1e-5)
    # Max Euclidean distance across landmarks must be normalized to 1.0.
    reshaped = vec_a.reshape(NUM_LANDMARKS, 3)
    assert np.isclose(np.max(np.linalg.norm(reshaped, axis=1)), 1.0, atol=1e-5)


def test_left_hand_mirroring_equivalence() -> None:
    right_pts = _make_sample_landmarks()
    left_pts = right_pts.copy()
    # Mirror x around wrist to simulate the same sign performed by the left hand.
    left_pts[:, 0] = 2.0 * right_pts[0, 0] - right_pts[:, 0]

    vec_right = extract_feature_vector(right_pts, handedness="Right", mirror_left_hand=True)
    vec_left_mirrored = extract_feature_vector(left_pts, handedness="Left", mirror_left_hand=True)
    vec_left_raw = extract_feature_vector(left_pts, handedness="Left", mirror_left_hand=False)

    np.testing.assert_allclose(vec_right, vec_left_mirrored, atol=1e-5)
    assert not np.allclose(vec_right, vec_left_raw)


def test_degenerate_landmarks_return_zeros_safely() -> None:
    collapsed = np.full((NUM_LANDMARKS, 3), 0.5, dtype=np.float32)
    vec = extract_feature_vector(collapsed)

    assert vec.shape == (FEATURE_VECTOR_SIZE,)
    assert np.all(np.isfinite(vec))
    np.testing.assert_array_equal(vec, np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32))


def test_invalid_landmarks_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Expected landmarks of shape"):
        extract_feature_vector(np.zeros((10, 3), dtype=np.float32))

    bad = _make_sample_landmarks()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_feature_vector(bad)


def test_pack_frame_features_padding() -> None:
    pts = _make_sample_landmarks()
    vec = extract_feature_vector(pts)
    hand = HandDetection(
        raw_landmarks=pts,
        world_landmarks=pts,
        feature_vector=vec,
        handedness="Right",
        confidence=0.95,
    )

    packed_empty = pack_frame_features([], max_hands=1)
    assert packed_empty.shape == (63,)
    np.testing.assert_array_equal(packed_empty, np.zeros(63, dtype=np.float32))

    packed_two = pack_frame_features([hand], max_hands=2)
    assert packed_two.shape == (126,)
    np.testing.assert_array_equal(packed_two[:63], vec)
    np.testing.assert_array_equal(packed_two[63:], np.zeros(63, dtype=np.float32))


class _StubImageDetector:
    """Deterministic detector: detects a hand on bright images, skips dark images."""

    def __init__(self, sample_landmarks: np.ndarray) -> None:
        self._sample = sample_landmarks

    def detect_image(self, bgr_image: np.ndarray) -> FrameHandResult:
        height, width = bgr_image.shape[:2]
        if float(bgr_image.mean()) < 10.0:
            return FrameHandResult(hands=[], timestamp_ms=0, image_width=width, image_height=height)

        vec = extract_feature_vector(self._sample, handedness="Right")
        hand = HandDetection(
            raw_landmarks=self._sample,
            world_landmarks=self._sample,
            feature_vector=vec,
            handedness="Right",
            confidence=0.98,
        )
        return FrameHandResult(hands=[hand], timestamp_ms=0, image_width=width, image_height=height)


def _write_png(path: Path, pixel_value: int) -> None:
    img = np.full((32, 32, 3), pixel_value, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def test_dataset_extraction_npz_and_csv(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "raw"
    _write_png(dataset_dir / "A" / "a1.png", 200)
    _write_png(dataset_dir / "A" / "a_nohand.png", 0)  # skipped
    _write_png(dataset_dir / "B" / "b1.png", 180)

    stub = _StubImageDetector(_make_sample_landmarks())

    npz_out = tmp_path / "out" / "landmarks.npz"
    report_npz = extract_landmarks_from_directory(dataset_dir, npz_out, detector=stub)
    assert report_npz.total_images == 3
    assert report_npz.extracted_count == 2
    assert report_npz.skipped_count == 1
    assert report_npz.per_class_counts == {"A": 1, "B": 1}

    data = np.load(npz_out)
    assert data["X"].shape == (2, 63)
    assert list(data["class_names"]) == ["A", "B"]
    assert list(data["labels"]) == ["A", "B"]

    csv_out = tmp_path / "out" / "landmarks.csv"
    report_csv = extract_landmarks_from_directory(dataset_dir, csv_out, detector=stub)
    assert report_csv.extracted_count == 2
    with csv_out.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 3  # header + 2 samples
    assert len(rows[0]) == 3 + 63
    assert rows[1][0] == "A"
    assert rows[2][0] == "B"


def test_classifier_contract() -> None:
    clf = SignClassifier()
    assert not clf.is_trained
    assert clf.predict(np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)) is None

    with pytest.raises(ValueError, match="Expected feature_vector"):
        clf.predict(np.zeros(10, dtype=np.float32))


def test_mediapipe_detector_image_and_video_modes() -> None:
    from hand_tracking import DEFAULT_MODEL_PATH, HandDetector

    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("hand_landmarker.task not downloaded yet")

    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    with HandDetector(mode="IMAGE", auto_download=False) as img_detector:
        img_res = img_detector.detect_image(blank_frame)
        assert img_res.image_width == 320
        assert img_res.image_height == 240
        assert img_res.hands == []

    with HandDetector(mode="VIDEO", auto_download=False) as vid_detector:
        res1 = vid_detector.detect_video_frame(blank_frame, timestamp_ms=100)
        # Duplicate timestamp must be auto-incremented safely without crashing MediaPipe.
        res2 = vid_detector.detect_video_frame(blank_frame, timestamp_ms=100)
        assert res1.timestamp_ms == 100
        assert res2.timestamp_ms == 101
        assert res2.hands == []


def test_hand_detection_is_picklable_and_worker_shuts_down_cleanly() -> None:
    import pickle
    import queue as py_queue
    import threading

    pts = _make_sample_landmarks()
    vec = extract_feature_vector(pts, handedness="Right")
    hand = HandDetection(
        raw_landmarks=pts,
        world_landmarks=pts,
        feature_vector=vec,
        handedness="Right",
        confidence=0.92,
    )

    # Must survive pickling for multiprocessing.Queue transport.
    restored = pickle.loads(pickle.dumps(hand))
    np.testing.assert_allclose(restored.feature_vector, hand.feature_vector)
    assert restored.handedness == "Right"

    # 1) Worker processes queued HandDetection and exits on None sentinel.
    stop_event_1 = threading.Event()
    landmark_q_1: py_queue.Queue = py_queue.Queue(maxsize=4)
    landmark_q_1.put(hand)
    landmark_q_1.put(None)

    clf = SignClassifier(stop_event_1)
    processed = clf.classificatorWorker(stop_event_1, landmark_q_1, poll_timeout=0.05)
    assert processed == 1
    assert stop_event_1.is_set()

    # 2) Worker blocked on empty queue exits promptly when stop_event is set (no hang).
    stop_event_2 = threading.Event()
    empty_q: py_queue.Queue = py_queue.Queue(maxsize=4)
    worker_thread = threading.Thread(
        target=clf.classificatorWorker,
        args=(stop_event_2, empty_q, 0.05),
        daemon=True,
    )
    worker_thread.start()
    stop_event_2.set()
    worker_thread.join(timeout=2.0)

    assert not worker_thread.is_alive(), "classificatorWorker hung instead of exiting on stop_event"


