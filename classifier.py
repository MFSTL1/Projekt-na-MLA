"""Static sign language classifier interface.

Takes normalized 63-float landmark feature vectors produced by `hand_tracking`
and maps them to static sign labels (alphabet letters and numbers).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from hand_tracking.features import FEATURE_VECTOR_SIZE


@dataclass(slots=True)
class SignPrediction:
    """Predicted static sign and confidence score."""

    label: str
    confidence: float


class SignClassifier:
    """Placeholder classifier ready for the ML training milestone.

    Expected inputs:
      - Training: X of shape (N, 63), y of shape (N,) exported by
        `hand_tracking.extract_landmarks_from_directory`.
      - Inference: feature_vector of shape (63,) from `HandDetection.feature_vector`.
    """

    def __init__(self) -> None:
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

    def save(self, path: str | Path) -> None:
        """Persist trained classifier weights and class labels to disk."""
        raise NotImplementedError("Model persistence will be added with classifier training.")

    @classmethod
    def load(cls, path: str | Path) -> SignClassifier:
        """Load a previously saved classifier from disk."""
        raise NotImplementedError("Model loading will be added with classifier training.")
