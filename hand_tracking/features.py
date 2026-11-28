"""Landmark feature normalization for static sign classification."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np

from .types import HandDetection

NUM_LANDMARKS = 21
LANDMARK_DIMS = 3
FEATURE_VECTOR_SIZE = NUM_LANDMARKS * LANDMARK_DIMS
WRIST_INDEX = 0


def extract_feature_vector(
    raw_landmarks: np.ndarray,
    handedness: str = "Right",
    mirror_left_hand: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Convert (21, 3) hand landmarks into a wrist-relative, scale-normalized (63,) vector.

    Normalization steps:
      1. Translate origin to wrist (landmark 0) for screen-position invariance.
      2. Optionally mirror X for left hands so one static classifier works for both hands.
      3. Divide by maximum Euclidean distance from the wrist for scale/distance invariance.
    """
    pts = np.asarray(raw_landmarks, dtype=np.float32)
    if pts.shape != (NUM_LANDMARKS, LANDMARK_DIMS):
        raise ValueError(
            f"Expected landmarks of shape ({NUM_LANDMARKS}, {LANDMARK_DIMS}), got {pts.shape}"
        )

    if not np.all(np.isfinite(pts)):
        raise ValueError("Landmarks contain non-finite (NaN or Inf) values.")

    relative = pts - pts[WRIST_INDEX]

    if mirror_left_hand and handedness.strip().lower() == "left":
        relative[:, 0] *= -1.0

    distances = np.linalg.norm(relative, axis=1)
    max_distance = float(np.max(distances))

    if max_distance > eps:
        relative = relative / max_distance
    else:
        relative = np.zeros_like(relative, dtype=np.float32)

    return np.ascontiguousarray(relative.reshape(FEATURE_VECTOR_SIZE), dtype=np.float32)


def pack_frame_features(
    hands: Sequence[HandDetection],
    max_hands: int = 1,
) -> np.ndarray:
    """Pack up to `max_hands` feature vectors into a fixed-size float32 vector.

    Missing hands are zero-padded. Useful for consistent model input shapes.
    """
    if max_hands < 1:
        raise ValueError("max_hands must be >= 1")

    packed = np.zeros(max_hands * FEATURE_VECTOR_SIZE, dtype=np.float32)
    for idx, hand in enumerate(hands[:max_hands]):
        start = idx * FEATURE_VECTOR_SIZE
        packed[start : start + FEATURE_VECTOR_SIZE] = hand.feature_vector
    return packed
