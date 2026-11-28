"""Static sign language classifier operating on MediaPipe hand landmark vectors.

Takes normalized 63-float landmark feature vectors produced by `hand_tracking`
and trains/runs a static sign classifier (SVM / Random Forest / MLP).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from hand_tracking.dataset import ImageHandDetector, extract_landmarks_from_directory
from hand_tracking.features import FEATURE_VECTOR_SIZE

ModelType = Literal["svm", "rf", "mlp"]
DEFAULT_CLASSIFIER_PATH = Path(__file__).resolve().parent / "models" / "sign_classifier.joblib"


@dataclass(slots=True)
class SignPrediction:
    """Predicted static sign and confidence score."""

    label: str
    confidence: float


@dataclass(slots=True)
class TrainingReport:
    """Metrics and metadata produced by `SignClassifier.train*` methods."""

    num_samples: int
    num_classes: int
    class_names: list[str]
    train_accuracy: float
    val_accuracy: float | None
    model_type: str
    per_class_counts: dict[str, int] = field(default_factory=dict)
    skipped_images: int = 0


def _build_estimator(
    model_type: ModelType,
    random_state: int,
    min_class_count: int = 5,
) -> Any:
    if model_type == "svm":
        base_svc = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            random_state=random_state,
        )
        if min_class_count >= 2:
            clf: Any = CalibratedClassifierCV(
                base_svc,
                cv=min(5, min_class_count),
                ensemble=False,
            )
        else:
            clf = base_svc
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_type == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=500,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'svm', 'rf', or 'mlp'.")


class SignClassifier:
    """Static sign classifier operating on normalized 63-float MediaPipe landmark vectors.

    Expected inputs:
      - Training: X of shape (N, 63), y of shape (N,) (integer indices or string labels),
        or a directory of labeled sign photos via `train_from_directory(...)`.
      - Inference: feature_vector of shape (63,) from `HandDetection.feature_vector`.
    """

    def __init__(
        self,
        model_type: ModelType = "svm",
        random_state: int = 42,
    ) -> None:
        self.model_type: ModelType = model_type
        self.random_state = random_state
        self.class_names: list[str] = []
        self._model: Any = None
        self._is_trained: bool = False

    @property
    def is_trained(self) -> bool:
        return self._is_trained and self._model is not None

    def train(
        self,
        features: np.ndarray,
        labels: np.ndarray | list[str] | list[int],
        class_names: list[str] | None = None,
        val_split: float = 0.2,
    ) -> TrainingReport:
        """Train a static sign classifier on extracted MediaPipe landmark feature vectors."""
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"Expected features of shape (N, {FEATURE_VECTOR_SIZE}), got {x.shape}"
            )
        if x.shape[0] == 0:
            raise ValueError("Cannot train on an empty feature dataset.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Training features contain non-finite (NaN or Inf) values.")

        raw_labels = np.asarray(labels)
        if raw_labels.ndim != 1 or raw_labels.shape[0] != x.shape[0]:
            raise ValueError(
                f"Expected labels of shape ({x.shape[0]},), got {raw_labels.shape}"
            )

        y_indices, resolved_names = self._encode_labels(raw_labels, class_names)
        unique_classes, counts = np.unique(y_indices, return_counts=True)
        if len(unique_classes) < 2:
            raise ValueError(
                "Need at least 2 distinct sign classes to train a classifier, "
                f"got {len(unique_classes)}."
            )

        per_class_counts = {
            resolved_names[int(cls_idx)]: int(cnt)
            for cls_idx, cnt in zip(unique_classes, counts)
        }

        # Optional stratified validation split to estimate generalization before final fit.
        val_accuracy: float | None = None
        min_count = int(np.min(counts))
        n_val = int(round(x.shape[0] * val_split))
        can_validate = (
            0.0 < val_split < 1.0
            and min_count >= 2
            and n_val >= len(unique_classes)
            and (x.shape[0] - n_val) >= len(unique_classes)
        )
        if can_validate:
            x_tr, x_val, y_tr, y_val = train_test_split(
                x,
                y_indices,
                test_size=val_split,
                stratify=y_indices,
                random_state=self.random_state,
            )
            _, tr_counts = np.unique(y_tr, return_counts=True)
            val_estimator = _build_estimator(
                self.model_type,
                self.random_state,
                min_class_count=int(np.min(tr_counts)),
            )
            val_estimator.fit(x_tr, y_tr)
            val_preds = val_estimator.predict(x_val)
            val_accuracy = float(accuracy_score(y_val, val_preds))

        # Fit final model on 100% of samples (important for small ~10-photo/class datasets).
        final_estimator = _build_estimator(
            self.model_type,
            self.random_state,
            min_class_count=min_count,
        )
        final_estimator.fit(x, y_indices)
        train_preds = final_estimator.predict(x)
        train_accuracy = float(accuracy_score(y_indices, train_preds))

        self._model = final_estimator
        self.class_names = resolved_names
        self._is_trained = True

        return TrainingReport(
            num_samples=int(x.shape[0]),
            num_classes=len(resolved_names),
            class_names=list(resolved_names),
            train_accuracy=train_accuracy,
            val_accuracy=val_accuracy,
            model_type=self.model_type,
            per_class_counts=per_class_counts,
        )

    def train_from_npz(
        self,
        npz_path: str | Path,
        val_split: float = 0.2,
    ) -> TrainingReport:
        """Train directly from an `.npz` dataset exported by `extract_landmarks_from_directory`."""
        path = Path(npz_path)
        if not path.is_file():
            raise FileNotFoundError(f"Landmark dataset not found: {path}")

        with np.load(path, allow_pickle=False) as data:
            x = data["X"]
            y = data["y"]
            class_names = [str(name) for name in data["class_names"].tolist()]

        return self.train(x, y, class_names=class_names, val_split=val_split)

    def train_from_directory(
        self,
        dataset_dir: str | Path,
        model_path: str | Path | None = None,
        mirror_left_hand: bool = True,
        min_detection_confidence: float = 0.5,
        save_dataset_path: str | Path | None = None,
        val_split: float = 0.2,
        detector: ImageHandDetector | None = None,
    ) -> TrainingReport:
        """Extract landmarks via MediaPipe from `<dataset_dir>/<label>/*.jpg` and train."""
        if save_dataset_path is not None:
            npz_path = Path(save_dataset_path)
            extraction = extract_landmarks_from_directory(
                input_dir=dataset_dir,
                output_path=npz_path,
                model_path=model_path,
                mirror_left_hand=mirror_left_hand,
                min_detection_confidence=min_detection_confidence,
                detector=detector,
            )
            report = self.train_from_npz(npz_path, val_split=val_split)
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                npz_path = Path(tmp_dir) / "extracted_landmarks.npz"
                extraction = extract_landmarks_from_directory(
                    input_dir=dataset_dir,
                    output_path=npz_path,
                    model_path=model_path,
                    mirror_left_hand=mirror_left_hand,
                    min_detection_confidence=min_detection_confidence,
                    detector=detector,
                )
                report = self.train_from_npz(npz_path, val_split=val_split)

        report.skipped_images = extraction.skipped_count
        return report

    def predict(
        self,
        feature_vector: np.ndarray,
        min_confidence: float = 0.0,
    ) -> SignPrediction | None:
        """Predict the sign for a single (63,) normalized hand feature vector."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (FEATURE_VECTOR_SIZE,):
            raise ValueError(
                f"Expected feature_vector of shape ({FEATURE_VECTOR_SIZE},), got {vec.shape}"
            )

        if not self.is_trained:
            return None

        batch = vec.reshape(1, FEATURE_VECTOR_SIZE)
        if hasattr(self._model, "predict_proba"):
            probs = self._model.predict_proba(batch)[0]
            best_pos = int(np.argmax(probs))
            confidence = float(probs[best_pos])
            classes = self._model.classes_
            class_idx = int(classes[best_pos])
        else:
            class_idx = int(self._model.predict(batch)[0])
            confidence = 1.0

        if confidence < min_confidence:
            return None

        return SignPrediction(label=self.class_names[class_idx], confidence=confidence)

    def save(self, path: str | Path = DEFAULT_CLASSIFIER_PATH) -> Path:
        """Persist trained classifier model and class labels to disk."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained SignClassifier.")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self._model,
            "class_names": list(self.class_names),
            "model_type": self.model_type,
            "feature_size": FEATURE_VECTOR_SIZE,
            "random_state": self.random_state,
        }
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CLASSIFIER_PATH) -> SignClassifier:
        """Load a previously saved classifier from disk."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Saved classifier not found: {source}")

        payload = joblib.load(source)
        feature_size = payload.get("feature_size")
        if feature_size != FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"Incompatible classifier feature size {feature_size}; "
                f"expected {FEATURE_VECTOR_SIZE}."
            )

        instance = cls(
            model_type=payload.get("model_type", "svm"),
            random_state=payload.get("random_state", 42),
        )
        instance._model = payload["model"]
        instance.class_names = [str(name) for name in payload["class_names"]]
        instance._is_trained = True
        return instance

    @staticmethod
    def _encode_labels(
        raw_labels: np.ndarray,
        class_names: list[str] | None,
    ) -> tuple[np.ndarray, list[str]]:
        if np.issubdtype(raw_labels.dtype, np.integer):
            y_int = raw_labels.astype(np.int64)
            if class_names is not None:
                resolved = [str(name) for name in class_names]
                if np.min(y_int) < 0 or np.max(y_int) >= len(resolved):
                    raise ValueError("Integer label index out of range for provided class_names.")
                return y_int, resolved
            unique_ids = sorted(int(v) for v in np.unique(y_int))
            id_to_idx = {val: idx for idx, val in enumerate(unique_ids)}
            mapped = np.array([id_to_idx[int(v)] for v in y_int], dtype=np.int64)
            return mapped, [str(v) for v in unique_ids]

        str_labels = [str(v) for v in raw_labels.tolist()]
        if class_names is not None:
            resolved = [str(name) for name in class_names]
            name_to_idx = {name: idx for idx, name in enumerate(resolved)}
            missing = set(str_labels) - set(name_to_idx)
            if missing:
                raise ValueError(f"Labels not found in class_names: {sorted(missing)}")
        else:
            resolved = sorted(set(str_labels))
            name_to_idx = {name: idx for idx, name in enumerate(resolved)}

        mapped = np.array([name_to_idx[lbl] for lbl in str_labels], dtype=np.int64)
        return mapped, resolved


# Backwards-compatible alias for earlier prototype code.
klasyfikator = SignClassifier


def load_classifier_if_available(
    classifier_path: str | Path | None = None,
) -> SignClassifier:
    """Load a saved classifier if present, otherwise return an untrained SignClassifier."""
    if classifier_path is not None:
        return SignClassifier.load(classifier_path)
    if DEFAULT_CLASSIFIER_PATH.is_file():
        return SignClassifier.load(DEFAULT_CLASSIFIER_PATH)
    return SignClassifier()
