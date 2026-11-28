"""Typed data structures for hand landmark detection results."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(slots=True)
class HandDetection:
    """Single detected hand with both UI-ready raw landmarks and ML-ready features."""

    raw_landmarks: np.ndarray
    """Image-normalized 3D landmarks of shape (21, 3), dtype float32."""

    world_landmarks: np.ndarray
    """Real-world metric 3D landmarks (meters) of shape (21, 3), dtype float32."""

    feature_vector: np.ndarray
    """Wrist-relative, scale-normalized feature vector of shape (63,), dtype float32."""

    handedness: str
    """Detected hand side: 'Left', 'Right', or 'Unknown'."""

    confidence: float
    """Handedness classification confidence in [0.0, 1.0]."""


@dataclass(slots=True)
class FrameHandResult:
    """Hand detection output for a single image or video frame."""

    hands: list[HandDetection] = field(default_factory=list)
    timestamp_ms: int = 0
    image_width: int = 0
    image_height: int = 0

    @property
    def has_hands(self) -> bool:
        return len(self.hands) > 0

    @property
    def primary_hand(self) -> HandDetection | None:
        return self.hands[0] if self.hands else None
