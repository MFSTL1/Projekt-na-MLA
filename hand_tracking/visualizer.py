"""Decoupled OpenCV debug overlay for drawing detected hand landmarks."""

from __future__ import annotations

import cv2
import numpy as np

from .types import FrameHandResult

# Standard 21-point MediaPipe hand skeleton topology.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm bridge
    (5, 9), (9, 13), (13, 17),
)


def draw_hand_detections(
    frame: np.ndarray,
    result: FrameHandResult,
    fps: float | None = None,
    prediction_text: str | None = None,
    in_place: bool = False,
    mirror_preview: bool = False,
) -> np.ndarray:
    """Draw 21 landmarks, skeleton connections, handedness, and optional FPS/prediction.

    If `mirror_preview=True`, the background frame and landmark x-coordinates are flipped
    horizontally for selfie-style display while keeping text readable and handedness accurate.
    """
    if mirror_preview:
        canvas = cv2.flip(frame, 1)
    else:
        canvas = frame if in_place else frame.copy()
    height, width = canvas.shape[:2]

    for hand in result.hands:
        pixel_points = [
            (
                int(round((1.0 - lm[0] if mirror_preview else lm[0]) * width)),
                int(round(lm[1] * height)),
            )
            for lm in hand.raw_landmarks
        ]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                canvas,
                pixel_points[start_idx],
                pixel_points[end_idx],
                (0, 220, 120),
                2,
                cv2.LINE_AA,
            )

        for idx, pt in enumerate(pixel_points):
            color = (0, 140, 255) if idx == 0 else (255, 255, 255)
            radius = 6 if idx == 0 else 4
            cv2.circle(canvas, pt, radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, radius, (30, 30, 30), 1, cv2.LINE_AA)

        wrist_x, wrist_y = pixel_points[0]
        label = f"{hand.handedness} ({hand.confidence:.2f})"
        cv2.putText(
            canvas,
            label,
            (max(10, wrist_x - 30), max(25, wrist_y + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    hud_y = 28
    if fps is not None:
        cv2.putText(
            canvas,
            f"FPS: {fps:.1f} | Hands: {len(result.hands)}",
            (12, hud_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (50, 255, 50),
            2,
            cv2.LINE_AA,
        )
        hud_y += 28

    if prediction_text:
        cv2.putText(
            canvas,
            f"Sign: {prediction_text}",
            (12, hud_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 220, 50),
            2,
            cv2.LINE_AA,
        )

    return canvas
