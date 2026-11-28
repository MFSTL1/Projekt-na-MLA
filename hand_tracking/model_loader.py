"""Download and resolve the MediaPipe HandLandmarker .task model bundle."""

from __future__ import annotations

from pathlib import Path
import urllib.request

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def ensure_hand_landmarker_model(
    model_path: str | Path | None = None,
    url: str = DEFAULT_MODEL_URL,
    auto_download: bool = True,
) -> Path:
    """Return the path to hand_landmarker.task, downloading it if absent."""
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if target.is_file() and target.stat().st_size > 0:
        return target

    if not auto_download:
        raise FileNotFoundError(
            f"MediaPipe model not found at '{target}'. "
            "Run 'python main.py download-model' or pass auto_download=True."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")

    try:
        with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as dst:
            while chunk := response.read(64 * 1024):
                dst.write(chunk)
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target
