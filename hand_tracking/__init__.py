"""MediaPipe-based hand tracking and static sign feature extraction."""

from .dataset import DatasetExtractionReport, extract_landmarks_from_directory
from .detector import HandDetector
from .features import (
    FEATURE_VECTOR_SIZE,
    LANDMARK_DIMS,
    NUM_LANDMARKS,
    extract_feature_vector,
    pack_frame_features,
)
from .model_loader import DEFAULT_MODEL_PATH, DEFAULT_MODEL_URL, ensure_hand_landmarker_model
from .sources import ThreadedCameraStream, iter_video_frames, load_image
from .types import FrameHandResult, HandDetection
from .visualizer import HAND_CONNECTIONS, draw_hand_detections

__all__ = [
    "DEFAULT_MODEL_PATH",
    "DEFAULT_MODEL_URL",
    "FEATURE_VECTOR_SIZE",
    "HAND_CONNECTIONS",
    "LANDMARK_DIMS",
    "NUM_LANDMARKS",
    "DatasetExtractionReport",
    "FrameHandResult",
    "HandDetection",
    "HandDetector",
    "ThreadedCameraStream",
    "draw_hand_detections",
    "ensure_hand_landmarker_model",
    "extract_feature_vector",
    "extract_landmarks_from_directory",
    "iter_video_frames",
    "load_image",
    "pack_frame_features",
]
