"""CLI entry point for Projekt-na-MLA hand tracking and dataset extraction."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

import classifier as cl
from classifier import SignClassifier
from hand_tracking import (
    HandDetector,
    ThreadedCameraStream,
    draw_hand_detections,
    ensure_hand_landmarker_model,
    extract_landmarks_from_directory,
)


def run_live(args: argparse.Namespace) -> int:
    """Run real-time threaded webcam hand tracking with optional debug preview."""
    classifier = SignClassifier()

    print("Initializing MediaPipe HandLandmarker...")
    with (
        HandDetector(
            model_path=args.model,
            mode="VIDEO",
            num_hands=args.num_hands,
            min_hand_detection_confidence=args.min_confidence,
            mirror_left_hand=not args.no_mirror_left,
        ) as detector,
        ThreadedCameraStream(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mirror=not args.no_mirror,
            record_path=args.record,
        ) as camera,
    ):
        window_name = "Sign Language Hand Tracking (Press Q or ESC to quit)"
        print("Live tracking started. Press 'q' or ESC in the preview window (or Ctrl+C) to stop.")

        prev_time = time.perf_counter()
        smoothed_fps = 0.0

        try:
            while camera.is_running:
                frame, timestamp_ms = camera.read_latest(timeout=1.0)
                if frame is None:
                    continue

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
                    prediction = classifier.predict(primary_hand.feature_vector)
                    if prediction is not None:
                        prediction_text = f"{prediction.label} ({prediction.confidence:.0%})"

                if args.no_preview:
                    if primary_hand is not None:
                        print(
                            f"[{timestamp_ms} ms] {primary_hand.handedness} hand "
                            f"({primary_hand.confidence:.2f}) | vec norm: "
                            f"{float(primary_hand.feature_vector.max()):.2f} | FPS: {smoothed_fps:.1f}"
                        )
                    continue

                annotated = draw_hand_detections(
                    frame,
                    result,
                    fps=smoothed_fps,
                    prediction_text=prediction_text,
                )
                cv2.imshow(window_name, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or ESC
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except KeyboardInterrupt:
            print("\nStopping live tracking...")
        finally:
            if not args.no_preview:
                cv2.destroyAllWindows()

    return 0


def run_multiprocess(args: argparse.Namespace) -> int:
    """Run the two-process HandLandmarker + classifier worker pipeline."""
    cl.handler(
        video_file=args.video,
        video_dir=str(args.video_dir),
        camera_index=args.camera,
        model_path=args.model,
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


def run_download_model(args: argparse.Namespace) -> int:
    """Download the MediaPipe hand_landmarker.task model bundle."""
    path = ensure_hand_landmarker_model(model_path=args.output, auto_download=True)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"MediaPipe model ready at: {path} ({size_mb:.2f} MB)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="projekt-na-mla",
        description="Static sign language hand tracking and landmark extraction using MediaPipe.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Live webcam command (lightweight threaded)
    live_parser = subparsers.add_parser("live", help="Run live webcam hand tracking preview.")
    live_parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0).")
    live_parser.add_argument("--width", type=int, default=640, help="Requested frame width (default: 640).")
    live_parser.add_argument("--height", type=int, default=480, help="Requested frame height (default: 480).")
    live_parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS (default: 30).")
    live_parser.add_argument("--num-hands", type=int, default=1, help="Max hands to track (default: 1).")
    live_parser.add_argument("--min-confidence", type=float, default=0.5, help="Detection confidence threshold.")
    live_parser.add_argument("--no-mirror", action="store_true", help="Disable webcam horizontal flip.")
    live_parser.add_argument("--no-mirror-left", action="store_true", help="Disable left-hand feature mirroring.")
    live_parser.add_argument("--no-preview", action="store_true", help="Run headless without OpenCV window.")
    live_parser.add_argument("--record", type=Path, default=None, help="Optional .mp4 path to record video.")
    live_parser.add_argument("--model", type=Path, default=None, help="Custom path to hand_landmarker.task.")
    live_parser.set_defaults(func=run_live)

    # Multiprocessing worker command (capture + classifier worker)
    mp_parser = subparsers.add_parser(
        "multiprocess",
        help="Run the multiprocessing capture + landmark classifier worker handler.",
    )
    mp_parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0).")
    mp_parser.add_argument("--video", type=str, default=None, help="Optional video file name instead of webcam.")
    mp_parser.add_argument("--video-dir", type=Path, default=Path("./"), help="Directory containing --video file.")
    mp_parser.add_argument("--model", type=Path, default=None, help="Custom path to hand_landmarker.task.")
    mp_parser.set_defaults(func=run_multiprocess)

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

    # Download model command
    dl_parser = subparsers.add_parser(
        "download-model",
        help="Download the MediaPipe hand_landmarker.task model bundle.",
    )
    dl_parser.add_argument("--output", type=Path, default=None, help="Optional custom output path.")
    dl_parser.set_defaults(func=run_download_model)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["live"])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
