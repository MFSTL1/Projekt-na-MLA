"""MediaPipe HandLandmarker wrapper for static images, video files, and live frames."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Literal

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from .features import extract_feature_vector
from .model_loader import ensure_hand_landmarker_model
from .types import FrameHandResult, HandDetection

RunningMode = Literal["IMAGE", "VIDEO"]


class HandDetector:
    """Wrapper around MediaPipe Tasks Vision HandLandmarker.

    Use mode='IMAGE' for independent training photos and mode='VIDEO' for
    sequential video files or live webcam frames.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        mode: RunningMode = "VIDEO",
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        mirror_left_hand: bool = True,
        auto_download: bool = True,
    ) -> None:
        if mode not in ("IMAGE", "VIDEO"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'IMAGE' or 'VIDEO'.")

        self.mode: RunningMode = mode
        self.num_hands = num_hands
        self.mirror_left_hand = mirror_left_hand
        self._last_timestamp_ms: int = -1

        resolved_model = ensure_hand_landmarker_model(
            model_path=model_path,
            auto_download=auto_download,
        )
        self.model_path = resolved_model

        mp_mode = (
            mp_vision.RunningMode.IMAGE
            if mode == "IMAGE"
            else mp_vision.RunningMode.VIDEO
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=mp_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect_image(self, bgr_image: np.ndarray) -> FrameHandResult:
        """Detect hands on a single independent BGR image (requires mode='IMAGE')."""
        if self.mode != "IMAGE":
            raise RuntimeError("detect_image() requires HandDetector(mode='IMAGE').")
        if self._landmarker is None:
            raise RuntimeError("HandDetector has been closed.")

        height, width = bgr_image.shape[:2]
        mp_image = self._to_mp_image(bgr_image)
        mp_result = self._landmarker.detect(mp_image)
        return self._convert_result(mp_result, width=width, height=height, timestamp_ms=0)

    def detect_video_frame(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> FrameHandResult:
        """Detect hands on a sequential BGR video/webcam frame (requires mode='VIDEO')."""
        if self.mode != "VIDEO":
            raise RuntimeError("detect_video_frame() requires HandDetector(mode='VIDEO').")
        if self._landmarker is None:
            raise RuntimeError("HandDetector has been closed.")

        if timestamp_ms is None:
            timestamp_ms = time.monotonic_ns() // 1_000_000

        # MediaPipe VIDEO mode requires strictly monotonically increasing timestamps.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        height, width = bgr_frame.shape[:2]
        mp_image = self._to_mp_image(bgr_frame)
        mp_result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        return self._convert_result(
            mp_result,
            width=width,
            height=height,
            timestamp_ms=timestamp_ms,
        )

    @staticmethod
    def _to_mp_image(bgr_frame: np.ndarray) -> mp.Image:
        if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] < 3:
            raise ValueError("Expected a 3-channel BGR image array.")
        rgb_frame = cv2.cvtColor(bgr_frame[:, :, :3], cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))

    def _convert_result(
        self,
        mp_result,
        width: int,
        height: int,
        timestamp_ms: int,
    ) -> FrameHandResult:
        hands: list[HandDetection] = []
        hand_landmarks_list = mp_result.hand_landmarks or []
        world_landmarks_list = mp_result.hand_world_landmarks or []
        handedness_list = mp_result.handedness or []

        for idx, landmarks in enumerate(hand_landmarks_list):
            raw_arr = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmarks],
                dtype=np.float32,
            )

            if idx < len(world_landmarks_list) and world_landmarks_list[idx]:
                world_arr = np.array(
                    [[lm.x, lm.y, lm.z] for lm in world_landmarks_list[idx]],
                    dtype=np.float32,
                )
            else:
                world_arr = np.zeros_like(raw_arr)

            if idx < len(handedness_list) and handedness_list[idx]:
                top_category = handedness_list[idx][0]
                handedness = top_category.category_name or "Unknown"
                confidence = float(top_category.score)
            else:
                handedness = "Unknown"
                confidence = 0.0

            feature_vec = extract_feature_vector(
                raw_arr,
                handedness=handedness,
                mirror_left_hand=self.mirror_left_hand,
            )

            hands.append(
                HandDetection(
                    raw_landmarks=raw_arr,
                    world_landmarks=world_arr,
                    feature_vector=feature_vec,
                    handedness=handedness,
                    confidence=confidence,
                )
            )

        return FrameHandResult(
            hands=hands,
            timestamp_ms=timestamp_ms,
            image_width=width,
            image_height=height,
        )
