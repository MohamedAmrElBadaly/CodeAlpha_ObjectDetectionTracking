from __future__ import annotations

import subprocess
from pathlib import Path

import cv2


def read_video_metadata(video_path: str | Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    if fps <= 0:
        fps = 30.0

    duration = frame_count / fps if fps > 0 else 0.0
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": duration,
    }


def create_mp4_writer(output_path: str | Path, fps: float,
                      width: int, height: int) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the output video writer.")
    return writer


def transcode_to_h264(source_path: str | Path,
                       output_path: str | Path) -> Path:
    """Convert OpenCV output to browser-friendly H.264 when possible."""
    source = Path(source_path)
    output = Path(output_path)
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg, "-y", "-i", str(source), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ]
        subprocess.run(command, check=True, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
        if output.exists() and output.stat().st_size > 0:
            return output
    except Exception:
        pass
    return source
