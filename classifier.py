"""Static sign language classifier interface and multiprocessing worker pipeline.

Uses MediaPipe HandLandmarker (`hand_tracking`) to extract normalized 63-float
landmark feature vectors and passes those vectors (rather than full annotated
frames) to the classifier worker.
"""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
import queue
import time
from typing import Any

import cv2
import numpy as np

from hand_tracking.detector import HandDetector
from hand_tracking.features import FEATURE_VECTOR_SIZE
from hand_tracking.sources import iter_video_frames, load_image
from hand_tracking.types import HandDetection
from hand_tracking.visualizer import draw_hand_detections


@dataclass(slots=True)
class SignPrediction:
    """Predicted static sign and confidence score."""

    label: str
    confidence: float


def _put_latest(target_queue: Any, item: Any) -> None:
    """Push `item` without blocking; drop the oldest unread item if full."""
    try:
        target_queue.put_nowait(item)
    except queue.Full:
        try:
            target_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            target_queue.put_nowait(item)
        except queue.Full:
            pass


def imageLoader(fileName: str, path: str = "./images") -> np.ndarray:
    """Load a BGR image from disk (supports Unicode paths on Windows)."""
    return load_image(Path(path) / fileName)


def videoLoader(
    fileName: str,
    path: str,
    stop_event: MpEvent,
    landmark_queue: Any,
    model_path: str | Path | None = None,
    num_hands: int = 1,
) -> None:
    """Read a video file, extract HandLandmarker vectors, and enqueue them for classification."""
    full_path = Path(path) / fileName
    if not full_path.is_file():
        print(f"Error opening the video file: {full_path}")
        stop_event.set()
        _put_latest(landmark_queue, None)
        return

    try:
        with HandDetector(mode="VIDEO", num_hands=num_hands, model_path=model_path) as detector:
            for frame, timestamp_ms in iter_video_frames(full_path):
                if stop_event.is_set():
                    break

                result = detector.detect_video_frame(frame, timestamp_ms=timestamp_ms)
                if result.primary_hand is not None:
                    _put_latest(landmark_queue, result.primary_hand)

                annotated = draw_hand_detections(frame, result)
                cv2.imshow("Video Hand Landmarks", annotated)

                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27) or stop_event.is_set():
                    break
    finally:
        stop_event.set()
        _put_latest(landmark_queue, None)
        cv2.destroyAllWindows()


def videoStreamHandler(
    stop_event: MpEvent,
    landmark_queue: Any,
    camera_index: int = 0,
    model_path: str | Path | None = None,
    num_hands: int = 1,
) -> None:
    """Capture live webcam frames, run HandLandmarker, and enqueue extracted landmark vectors."""
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        print("Cannot connect to camera")
        capture.release()
        stop_event.set()
        _put_latest(landmark_queue, None)
        return

    capture.set(cv2.CAP_PROP_FPS, 30)
    previous_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        with HandDetector(mode="VIDEO", num_hands=num_hands, model_path=model_path) as detector:
            while capture.isOpened() and not stop_event.is_set():
                ret, frame = capture.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (800, 600))
                timestamp_ms = time.monotonic_ns() // 1_000_000

                # Run HandLandmarker on the clean frame before drawing any debug overlays.
                result = detector.detect_video_frame(frame, timestamp_ms=timestamp_ms)
                if result.primary_hand is not None:
                    _put_latest(landmark_queue, result.primary_hand)

                current_time = time.perf_counter()
                dt = max(current_time - previous_time, 1e-6)
                previous_time = current_time
                instant_fps = 1.0 / dt
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else (0.85 * smoothed_fps + 0.15 * instant_fps)
                )

                annotated = draw_hand_detections(frame, result, fps=smoothed_fps)
                cv2.imshow("Hand Landmarks", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or stop_event.is_set():
                    break
                if cv2.getWindowProperty("Hand Landmarks", cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        stop_event.set()
        _put_latest(landmark_queue, None)
        capture.release()
        cv2.destroyAllWindows()


class SignClassifier:
    """Static sign classifier ready for the ML training milestone.

    Expected inputs:
      - Training: X of shape (N, 63), y of shape (N,) exported by
        `hand_tracking.extract_landmarks_from_directory`.
      - Inference: feature_vector of shape (63,) from `HandDetection.feature_vector`.
    """

    def __init__(self, stop_event: MpEvent | None = None) -> None:
        self.stop_event = stop_event
        self.class_names: list[str] = []
        self._is_trained: bool = False

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def train(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        class_names: list[str] | None = None,
    ) -> None:
        """Train a static sign classifier on extracted landmark feature vectors."""
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"Expected features of shape (N, {FEATURE_VECTOR_SIZE}), got {x.shape}"
            )
        raise NotImplementedError(
            "Model training is scheduled for the classifier milestone. "
            "Use `python main.py extract` to prepare landmark datasets first."
        )

    def predict(self, feature_vector: np.ndarray) -> SignPrediction | None:
        """Predict the sign for a single (63,) normalized hand feature vector."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (FEATURE_VECTOR_SIZE,):
            raise ValueError(
                f"Expected feature_vector of shape ({FEATURE_VECTOR_SIZE},), got {vec.shape}"
            )

        if not self._is_trained:
            return None

        raise NotImplementedError("Connect trained model inference here.")

    def classificatorWorker(
        self,
        stop_event: MpEvent,
        landmark_queue: Any,
        poll_timeout: float = 0.2,
    ) -> int:
        """Consume extracted hand landmark vectors from `landmark_queue` until stopped."""
        processed = 0
        try:
            while not stop_event.is_set():
                try:
                    item = landmark_queue.get(timeout=poll_timeout)
                except queue.Empty:
                    continue

                if item is None:
                    break

                if isinstance(item, HandDetection):
                    feature_vector = item.feature_vector
                    handedness = item.handedness
                    confidence = item.confidence
                else:
                    feature_vector = np.asarray(item, dtype=np.float32)
                    handedness = "Unknown"
                    confidence = 0.0

                prediction = self.predict(feature_vector)
                processed += 1

                if prediction is not None:
                    print(
                        f"Predicted sign: {prediction.label} ({prediction.confidence:.0%}) "
                        f"[{handedness} hand]"
                    )
                else:
                    print(
                        f"Landmark vector received: shape={feature_vector.shape} "
                        f"({handedness}, conf={confidence:.2f})"
                    )
        finally:
            stop_event.set()

        return processed

    def save(self, path: str | Path) -> None:
        """Persist trained classifier weights and class labels to disk."""
        raise NotImplementedError("Model persistence will be added with classifier training.")

    @classmethod
    def load(cls, path: str | Path) -> SignClassifier:
        """Load a previously saved classifier from disk."""
        raise NotImplementedError("Model loading will be added with classifier training.")


# Backwards-compatible alias for earlier prototype code.
klasyfikator = SignClassifier


def handler(
    video_file: str | None = None,
    video_dir: str = "./",
    camera_index: int = 0,
    model_path: str | Path | None = None,
) -> None:
    """Launch capture/HandLandmarker process and classifier worker process."""
    stop_event = multiprocessing.Event()
    landmark_queue: multiprocessing.Queue = multiprocessing.Queue(maxsize=4)

    clf = SignClassifier(stop_event)
    worker_proc = multiprocessing.Process(
        target=clf.classificatorWorker,
        args=(stop_event, landmark_queue),
        name="ClassifierWorker",
    )

    if video_file is not None:
        source_proc = multiprocessing.Process(
            target=videoLoader,
            args=(video_file, video_dir, stop_event, landmark_queue, model_path),
            name="VideoLoader",
        )
    else:
        source_proc = multiprocessing.Process(
            target=videoStreamHandler,
            args=(stop_event, landmark_queue, camera_index, model_path),
            name="VideoStreamHandler",
        )

    worker_proc.start()
    source_proc.start()

    try:
        source_proc.join()
    except KeyboardInterrupt:
        stop_event.set()
        _put_latest(landmark_queue, None)
    finally:
        stop_event.set()
        _put_latest(landmark_queue, None)
        worker_proc.join(timeout=3.0)
        if worker_proc.is_alive():
            worker_proc.terminate()
            worker_proc.join(timeout=1.0)
        if source_proc.is_alive():
            source_proc.terminate()
            source_proc.join(timeout=1.0)
