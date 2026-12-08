from __future__ import annotations
from queue import Full

import argparse
from collections.abc import Iterator
from pathlib import Path
import time
import multiprocessing

import cv2
import numpy as np

from classifier import DEFAULT_CLASSIFIER_PATH, SignClassifier, load_classifier_if_available
from hand_tracking import (
    HandDetector,
    ThreadedCameraStream,
    draw_hand_detections,
    ensure_hand_landmarker_model,
    extract_landmarks_from_directory,
    iter_video_frames,
)


def _iter_camera_frames(camera, stop_event=None):
    while camera.is_running:
        if stop_event is not None and stop_event.is_set():
            break
        frame, timestamp_ms = camera.read_latest(timeout=0.1)
        if frame is not None:
            yield frame, timestamp_ms


def _run_tracking_loop(
    frame_stream: Iterator[tuple[np.ndarray, int]],
    detector: HandDetector,
    classifier: SignClassifier,
    args: argparse.Namespace,
) -> None:
    window_name = "Sign Language Hand Tracking (Press Q or ESC to quit)"
    prev_time = time.perf_counter()
    smoothed_fps = 0.0
    output_queue = multiprocessing.Queue(maxsize=2)

    try:
        for frame, timestamp_ms in frame_stream:
            result = detector.detect_video_frame(frame, timestamp_ms=timestamp_ms)

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            instant_fps = 1.0 / dt
            smoothed_fps = (
                instant_fps
                if smoothed_fps == 0.0
                else (0.85 * smoothed_fps + 0.15 * instant_fps)
            )

            prediction_text: str | None = None
            primary_hand = result.primary_hand
            if primary_hand is not None:
                prediction = classifier.predict(
                    primary_hand.feature_vector,
                    min_confidence=args.min_sign_confidence,
                )
                if prediction is not None:
                    prediction_text = f"{prediction.label} ({prediction.confidence:.0%})"

            if args.no_preview:
                if primary_hand is not None:
                    sign_info = f" | Sign: {prediction_text}" if prediction_text else ""
                    print(
                        f"[{timestamp_ms} ms] {primary_hand.handedness} hand "
                        f"({primary_hand.confidence:.2f}){sign_info} | FPS: {smoothed_fps:.1f}"
                    )
                continue

            annotated = draw_hand_detections(
                frame,
                result,
                fps=smoothed_fps,
                prediction_text=prediction_text,
                mirror_preview=args.mirror,
            )
            publish_frame(output_queue, {
                "type": "frame",
                "image": annotated,
                "prediction": prediction_text or "No sign detected",
                "fps": smoothed_fps,
                "hands": len(result.hands),
            })

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print("\nStopping hand tracking...")
    finally:
        if not args.no_preview:
            cv2.destroyAllWindows()

def publish_frame(output_queue, message):
    try:
        output_queue.put_nowait(message)
    except Full:
        pass


def process_frames(
    frame_stream,
    detector,
    classifier,
    output_queue,
    stop_event,
    mirror=False,
    min_sign_confidence=0.0,
):
    prev_time = time.perf_counter()
    smoothed_fps = 0.0

    for frame, timestamp_ms in frame_stream:

        if stop_event.is_set():
            break

        result = detector.detect_video_frame(
            frame,
            timestamp_ms=timestamp_ms,
        )

        now = time.perf_counter()
        dt = max(now - prev_time, 1e-6)
        prev_time = now

        instant_fps = 1.0 / dt
        smoothed_fps = (
            instant_fps
            if smoothed_fps == 0.0
            else 0.85 * smoothed_fps + 0.15 * instant_fps
        )

        prediction_text = None
        primary_hand = result.primary_hand

        if primary_hand is not None:
            prediction = classifier.predict(
                primary_hand.feature_vector,
                min_confidence=min_sign_confidence,
            )

            if prediction is not None:
                prediction_text = (
                    f"{prediction.label} "
                    f"({prediction.confidence:.0%})"
                )

        annotated = draw_hand_detections(
            frame,
            result,
            fps=smoothed_fps,
            prediction_text=prediction_text,
            mirror_preview=mirror,
        )

        message = {
            "type": "frame",
            "image": annotated,
            "prediction": prediction_text or "No sign detected",
            "fps": smoothed_fps,
            "hands": len(result.hands),
        }

        try:
            output_queue.put_nowait(message)
        except Full:
            pass

def vision_worker(
    source,
    output_queue,
    stop_event,
    model_path=None,
    classifier_path=None,
    mirror=False,
):
    try:
        classifier = load_classifier_if_available(classifier_path)
        if classifier.is_trained:
            print(
                f"Loaded classifier: {classifier.class_names}"
            )
        else:
            print("WARNING: No trained classifier loaded!")

        with HandDetector(
            model_path=model_path,
            mode="VIDEO",
            num_hands=1,
        ) as detector:

            if source["type"] == "camera":
                with ThreadedCameraStream(
                    camera_index=source.get("camera_index", 0),
                    width=640,
                    height=480,
                    fps=30,
                    mirror=False,
                ) as camera:

                    process_frames(
                        _iter_camera_frames(camera, stop_event),
                        detector,
                        classifier,
                        output_queue,
                        stop_event,
                        mirror,
                    )

            elif source["type"] == "video":
                process_frames(
                    iter_video_frames(source["path"]),
                    detector,
                    classifier,
                    output_queue,
                    stop_event,
                    mirror,
                )

    except Exception as exc:
        try:
            output_queue.put({
                "type": "error",
                "message": str(exc),
            }, timeout=1)
        except Full:
            pass

def run_live(args: argparse.Namespace) -> int:
    """Run hand tracking on either a live webcam feed or a video file (`--video`)."""
    classifier = load_classifier_if_available(args.classifier)
    if classifier.is_trained:
        print(
            f"Loaded trained classifier ({len(classifier.class_names)} classes: "
            f"{classifier.class_names})."
        )
    else:
        print("No trained classifier loaded yet (tracking landmarks only).")

    print("Initializing MediaPipe HandLandmarker...")
    with HandDetector(
        model_path=args.model,
        mode="VIDEO",
        num_hands=args.num_hands,
        min_hand_detection_confidence=args.min_confidence,
        mirror_left_hand=not args.no_mirror_left,
    ) as detector:
        if args.video is not None:
            print(f"Processing video file: {args.video} (press 'q' or ESC to stop)")
            _run_tracking_loop(
                iter_video_frames(args.video),
                detector=detector,
                classifier=classifier,
                args=args,
            )
        else:
            with ThreadedCameraStream(
                camera_index=args.camera,
                width=args.width,
                height=args.height,
                fps=args.fps,
                mirror=False,
                record_path=args.record,
            ) as camera:
                print(
                    "Live tracking started. Press 'q' or ESC in the preview window "
                    "(or Ctrl+C) to stop."
                )
                _run_tracking_loop(
                    _iter_camera_frames(camera),
                    detector=detector,
                    classifier=classifier,
                    args=args,
                )

    return 0


def run_extract(args: argparse.Namespace) -> int:
    """Extract normalized hand landmark vectors from a labeled photo dataset."""
    report = extract_landmarks_from_directory(
        input_dir=args.input,
        output_path=args.output,
        model_path=args.model,
        mirror_left_hand=not args.no_mirror_left,
        min_detection_confidence=args.min_confidence,
    )

    print(f"Dataset saved to: {report.output_path}")
    print(
        f"Processed {report.total_images} images: "
        f"{report.extracted_count} extracted, {report.skipped_count} skipped."
    )
    for label, count in report.per_class_counts.items():
        print(f"  - {label}: {count} samples")

    if report.skipped_files:
        preview = report.skipped_files[:10]
        print("Skipped images (no hand detected or unreadable):")
        for path in preview:
            print(f"  * {path}")
        if len(report.skipped_files) > len(preview):
            print(f"  ... and {len(report.skipped_files) - len(preview)} more.")

    return 0


def run_train(args: argparse.Namespace) -> int:
    """Train a static sign classifier from a photo directory (via MediaPipe) or `.npz` dataset."""
    clf = SignClassifier(model_type=args.model_type)
    input_path: Path = args.input

    if input_path.is_dir():
        print(f"Extracting MediaPipe landmarks from '{input_path}' and training ({args.model_type})...")
        report = clf.train_from_directory(
            dataset_dir=input_path,
            model_path=args.model,
            mirror_left_hand=not args.no_mirror_left,
            min_detection_confidence=args.min_confidence,
            save_dataset_path=args.save_dataset,
            val_split=args.val_split,
        )
    elif input_path.is_file() and input_path.suffix.lower() == ".npz":
        print(f"Training ({args.model_type}) from landmark dataset '{input_path}'...")
        report = clf.train_from_npz(input_path, val_split=args.val_split)
    else:
        raise FileNotFoundError(
            f"Input '{input_path}' must be either a labeled photo directory or an `.npz` dataset."
        )

    saved_path = clf.save(args.output)
    print(f"Trained classifier saved to: {saved_path}")
    print(
        f"Classes ({report.num_classes}): {', '.join(report.class_names)} | "
        f"Samples: {report.num_samples} (skipped images: {report.skipped_images})"
    )
    val_str = f"{report.val_accuracy:.1%}" if report.val_accuracy is not None else "n/a (too few samples)"
    print(f"Train accuracy: {report.train_accuracy:.1%} | Validation accuracy: {val_str}")
    for label, count in report.per_class_counts.items():
        print(f"  - {label}: {count} samples")

    return 0


def run_download_model(args: argparse.Namespace) -> int:
    """Download the MediaPipe hand_landmarker.task model bundle."""
    path = ensure_hand_landmarker_model(model_path=args.output, auto_download=True)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"MediaPipe model ready at: {path} ({size_mb:.2f} MB)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="projekt-na-mla",
        description="Static sign language hand tracking, landmark extraction, and training using MediaPipe.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Live webcam / video file tracking command
    live_parser = subparsers.add_parser(
        "live",
        help="Run hand tracking on a live webcam feed or video file (--video).",
    )
    live_parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0).")
    live_parser.add_argument("--video", type=Path, default=None, help="Optional video file to process instead of webcam.")
    live_parser.add_argument("--width", type=int, default=640, help="Requested frame width (default: 640).")
    live_parser.add_argument("--height", type=int, default=480, help="Requested frame height (default: 480).")
    live_parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS (default: 30).")
    live_parser.add_argument("--num-hands", type=int, default=1, help="Max hands to track (default: 1).")
    live_parser.add_argument("--min-confidence", type=float, default=0.5, help="Hand detection threshold.")
    live_parser.add_argument("--min-sign-confidence", type=float, default=0.0, help="Min sign confidence to display.")
    live_parser.add_argument("--mirror", action="store_true", help="Mirror the preview window (selfie view) without affecting handedness.")
    live_parser.add_argument("--no-mirror-left", action="store_true", help="Disable left-hand feature mirroring.")
    live_parser.add_argument("--no-preview", action="store_true", help="Run headless without OpenCV window.")
    live_parser.add_argument("--record", type=Path, default=None, help="Optional .mp4 path to record webcam video.")
    live_parser.add_argument("--model", type=Path, default=None, help="Custom path to hand_landmarker.task.")
    live_parser.add_argument("--classifier", type=Path, default=None, help="Path to trained .joblib classifier.")
    live_parser.set_defaults(func=run_live)

    # Batch dataset extraction command
    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract normalized hand landmark vectors from <input>/<label>/*.jpg.",
    )
    extract_parser.add_argument("--input", type=Path, required=True, help="Root folder of labeled sign photos.")
    extract_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output file path (.npz or .csv).",
    )
    extract_parser.add_argument("--min-confidence", type=float, default=0.5, help="Detection confidence threshold.")
    extract_parser.add_argument("--no-mirror-left", action="store_true", help="Disable left-hand feature mirroring.")
    extract_parser.add_argument("--model", type=Path, default=None, help="Custom path to hand_landmarker.task.")
    extract_parser.set_defaults(func=run_extract)

    # Train classifier command
    train_parser = subparsers.add_parser(
        "train",
        help="Train a static sign classifier from a labeled photo folder or `.npz` dataset.",
    )
    train_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Labeled photo directory (<dir>/<label>/*.jpg) or pre-extracted `.npz` dataset.",
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CLASSIFIER_PATH,
        help=f"Output path for trained classifier (default: {DEFAULT_CLASSIFIER_PATH.name}).",
    )
    train_parser.add_argument(
        "--model-type",
        choices=("svm", "rf", "mlp"),
        default="svm",
        help="Classifier architecture: svm (default, best for small datasets), rf, or mlp.",
    )
    train_parser.add_argument("--val-split", type=float, default=0.2, help="Stratified validation split (default: 0.2).")
    train_parser.add_argument("--min-confidence", type=float, default=0.5, help="Hand detection threshold for photos.")
    train_parser.add_argument("--no-mirror-left", action="store_true", help="Disable left-hand feature mirroring.")
    train_parser.add_argument("--save-dataset", type=Path, default=None, help="Optionally save extracted `.npz` dataset.")
    train_parser.add_argument("--model", type=Path, default=None, help="Custom path to hand_landmarker.task.")
    train_parser.set_defaults(func=run_train)

    # Download model command
    dl_parser = subparsers.add_parser(
        "download-model",
        help="Download the MediaPipe hand_landmarker.task model bundle.",
    )
    dl_parser.add_argument("--output", type=Path, default=None, help="Optional custom output path.")
    dl_parser.set_defaults(func=run_download_model)

    return parser