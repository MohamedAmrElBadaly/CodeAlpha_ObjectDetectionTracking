from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from src.tracker_engine import TrackingConfig, TrackingSession


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time webcam object detection and multi-object tracking."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO model weights.")
    parser.add_argument(
        "--tracker", default="botsort.yaml",
        choices=["botsort.yaml", "bytetrack.yaml", "ocsort.yaml",
                 "deepocsort.yaml", "fasttrack.yaml", "tracktrack.yaml"])
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Examples: cpu or 0.")
    parser.add_argument("--no-trails", action="store_true")
    parser.add_argument("--no-line-counter", action="store_true")
    parser.add_argument("--line-position", type=float, default=0.60)
    parser.add_argument("--record", action="store_true",
                        help="Save outputs/webcam_tracking.mp4.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrackingConfig(
        model_name=args.model, tracker=args.tracker,
        confidence=args.confidence, iou=args.iou, image_size=args.imgsz,
        device=args.device, show_trails=not args.no_trails,
        enable_line_counter=not args.no_line_counter,
        line_position=args.line_position)
    session = TrackingSession(config)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera {args.camera}. Close other camera apps or try --camera 1."
        )

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.record:
        Path("outputs").mkdir(exist_ok=True)
        writer = cv2.VideoWriter("outputs/webcam_tracking.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_index = 0
    start = time.perf_counter()
    print("VisionTrack AI webcam mode started.")
    print("Press Q to quit. Press S to save a screenshot.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            processing_fps = frame_index / max(time.perf_counter() - start, 1e-9)
            annotated, _ = session.process_frame(
                frame, frame_index, fps, processing_fps)
            if writer is not None:
                writer.write(annotated)

            cv2.imshow("VisionTrack AI - Press Q to quit", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                Path("outputs").mkdir(exist_ok=True)
                path = Path("outputs") / f"webcam_frame_{frame_index}.jpg"
                cv2.imwrite(str(path), annotated)
                print(f"Saved screenshot: {path}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print("Session summary:")
    for key, value in session.summary().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
