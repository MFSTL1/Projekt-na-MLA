"""Image, video file, and lightweight threaded webcam input sources."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import threading
import time

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load a BGR image from disk (supports Unicode paths on Windows)."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image file: {img_path}")
    return image


def iter_video_frames(
    path: str | Path,
    max_frames: int | None = None,
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield (bgr_frame, timestamp_ms) tuples from a video file."""
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval_ms = (1000.0 / fps) if fps and fps > 0 else 33.33
        last_ts = -1
        frame_count = 0

        while True:
            if max_frames is not None and frame_count >= max_frames:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp_ms = int(pos_ms) if pos_ms > 0 else int(frame_count * frame_interval_ms)
            if timestamp_ms <= last_ts:
                timestamp_ms = last_ts + 1
            last_ts = timestamp_ms

            yield frame, timestamp_ms
            frame_count += 1
    finally:
        cap.release()


class ThreadedCameraStream:
    """Lightweight threaded webcam reader with a latest-frame buffer.

    Continuously captures frames on a background daemon thread so slow downstream
    processing never builds up frame queue latency.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = False,
        record_path: str | Path | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self.record_path = Path(record_path) if record_path is not None else None

        self._cap: cv2.VideoCapture | None = None
        self._writer: cv2.VideoWriter | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_ready = threading.Condition()

        self._latest_frame: np.ndarray | None = None
        self._latest_timestamp_ms: int = 0
        self._latest_frame_id: int = 0
        self._last_read_id: int = 0

    def start(self) -> ThreadedCameraStream:
        """Open the camera and start the background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"Could not open camera index {self.camera_index}.")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="CameraCaptureThread",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Signal the background thread to stop and release camera resources."""
        self._stop_event.set()
        with self._frame_ready:
            self._frame_ready.notify_all()

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._writer is not None:
            self._writer.release()
            self._writer = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_running(self) -> bool:
        return not self._stop_event.is_set() and self._thread is not None and self._thread.is_alive()

    def read_latest(self, timeout: float = 1.0) -> tuple[np.ndarray | None, int]:
        """Return the latest unseen (frame, timestamp_ms), or (None, 0) on timeout/stop."""
        with self._frame_ready:
            has_new = self._frame_ready.wait_for(
                lambda: self._latest_frame_id > self._last_read_id or self._stop_event.is_set(),
                timeout=timeout,
            )
            if not has_new or self._latest_frame is None:
                return None, 0

            self._last_read_id = self._latest_frame_id
            return self._latest_frame.copy(), self._latest_timestamp_ms

    def _capture_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            if self.mirror:
                frame = cv2.flip(frame, 1)

            if self.record_path is not None:
                self._write_record_frame(frame)

            timestamp_ms = time.monotonic_ns() // 1_000_000
            with self._frame_ready:
                self._latest_frame = frame
                self._latest_timestamp_ms = timestamp_ms
                self._latest_frame_id += 1
                self._frame_ready.notify_all()

    def _write_record_frame(self, frame: np.ndarray) -> None:
        if self._writer is None and self.record_path is not None:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.record_path),
                fourcc,
                float(self.fps),
                (width, height),
            )
        if self._writer is not None:
            self._writer.write(frame)

    def __enter__(self) -> ThreadedCameraStream:
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
