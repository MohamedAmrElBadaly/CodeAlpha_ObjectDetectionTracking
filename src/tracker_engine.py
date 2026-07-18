from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass(slots=True)
class TrackingConfig:
    model_name: str = "yolo26n.pt"
    tracker: str = "botsort.yaml"
    confidence: float = 0.35
    iou: float = 0.50
    image_size: int = 640
    class_ids: list[int] | None = None
    device: str | None = None
    show_trails: bool = True
    trail_length: int = 35
    enable_line_counter: bool = True
    line_position: float = 0.60
    crossing_cooldown_frames: int = 15


class TrackingSession:
    """Run YOLO detection and multi-object tracking while collecting analytics."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.model = YOLO(config.model_name)
        self.model.predictor = None

        self.track_history: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=config.trail_length)
        )
        self.previous_centers: dict[int, tuple[int, int]] = {}
        self.last_cross_frame: dict[int, int] = {}

        self.unique_track_ids: set[int] = set()
        self.unique_ids_by_class: dict[str, set[int]] = defaultdict(set)

        self.detection_records: list[dict[str, Any]] = []
        self.crossing_events: list[dict[str, Any]] = []
        self.frame_metrics: list[dict[str, Any]] = []

        self.crossing_up = 0
        self.crossing_down = 0
        self.total_inference_ms = 0.0
        self.processed_frames = 0

    @staticmethod
    def _track_color(track_id: int, class_id: int) -> tuple[int, int, int]:
        seed = max(track_id, 0) * 47 + class_id * 89
        return (
            60 + (seed * 37) % 195,
            60 + (seed * 17) % 195,
            60 + (seed * 29) % 195,
        )

    @staticmethod
    def _draw_label(frame: np.ndarray, text: str, x: int, y: int,
                    color: tuple[int, int, int]) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.52
        thickness = 1
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        x = max(0, x)
        y = max(height + baseline + 4, y)
        cv2.rectangle(frame, (x, y - height - baseline - 8),
                      (x + width + 10, y + 2), color, -1)
        cv2.putText(frame, text, (x + 5, y - baseline - 3), font, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_hud(frame: np.ndarray, frame_index: int, active_tracks: int,
                  unique_tracks: int, processing_fps: float,
                  crossing_up: int, crossing_down: int,
                  line_enabled: bool) -> None:
        lines = [
            f"Frame: {frame_index:,}",
            f"Processing FPS: {processing_fps:.1f}",
            f"Active tracks: {active_tracks}",
            f"Unique IDs: {unique_tracks}",
        ]
        if line_enabled:
            lines.extend([f"Crossing UP: {crossing_up}",
                          f"Crossing DOWN: {crossing_down}"])

        panel_width = 235
        panel_height = 18 + len(lines) * 25
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (12 + panel_width, 12 + panel_height),
                      (15, 20, 30), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        for index, line in enumerate(lines):
            cv2.putText(frame, line, (25, 40 + index * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (240, 245, 255), 1, cv2.LINE_AA)

    def _track_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": self.config.tracker,
            "conf": self.config.confidence,
            "iou": self.config.iou,
            "imgsz": self.config.image_size,
            "verbose": False,
        }
        if self.config.class_ids:
            kwargs["classes"] = self.config.class_ids
        if self.config.device:
            kwargs["device"] = self.config.device
        return kwargs

    def process_frame(self, frame: np.ndarray, frame_index: int,
                      source_fps: float, processing_fps: float = 0.0
                      ) -> tuple[np.ndarray, dict[str, Any]]:
        result = self.model.track(frame, **self._track_kwargs())[0]
        annotated = frame.copy()

        frame_height, frame_width = frame.shape[:2]
        line_y = int(frame_height * self.config.line_position)
        timestamp = frame_index / source_fps if source_fps > 0 else 0.0

        if self.config.enable_line_counter:
            cv2.line(annotated, (0, line_y), (frame_width, line_y),
                     (0, 215, 255), 2)
            cv2.putText(annotated, "COUNTING LINE",
                        (max(10, frame_width - 185), max(25, line_y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 215, 255), 2, cv2.LINE_AA)

        boxes = result.boxes
        active_tracks = 0
        current_class_counts: dict[str, int] = defaultdict(int)

        inference_ms = float(result.speed.get("inference", 0.0)) if result.speed else 0.0
        self.total_inference_ms += inference_ms

        if boxes is not None and len(boxes) > 0:
            xyxy_values = boxes.xyxy.cpu().numpy()
            confidence_values = boxes.conf.cpu().numpy()
            class_values = boxes.cls.int().cpu().numpy()
            track_values = (boxes.id.int().cpu().tolist()
                            if boxes.id is not None else [-1] * len(boxes))

            for xyxy, confidence, class_id, track_id in zip(
                xyxy_values, confidence_values, class_values, track_values
            ):
                x1, y1, x2, y2 = map(int, xyxy)
                class_id = int(class_id)
                track_id = int(track_id)
                class_name = str(result.names[class_id])
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                current_class_counts[class_name] += 1
                if track_id >= 0:
                    active_tracks += 1
                    self.unique_track_ids.add(track_id)
                    self.unique_ids_by_class[class_name].add(track_id)

                color = self._track_color(track_id, class_id)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                id_text = f"ID {track_id}" if track_id >= 0 else "Detecting"
                self._draw_label(annotated,
                                 f"{id_text} | {class_name} | {float(confidence):.0%}",
                                 x1, y1, color)
                cv2.circle(annotated, (center_x, center_y), 4, color, -1)

                if track_id >= 0:
                    history = self.track_history[track_id]
                    history.append((center_x, center_y))
                    if self.config.show_trails and len(history) > 1:
                        points = np.array(history, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(annotated, [points], False, color, 2)

                    previous = self.previous_centers.get(track_id)
                    if self.config.enable_line_counter and previous is not None:
                        previous_y = previous[1]
                        cooldown_passed = (
                            frame_index - self.last_cross_frame.get(track_id, -10_000)
                            >= self.config.crossing_cooldown_frames
                        )
                        direction: str | None = None
                        if cooldown_passed and previous_y < line_y <= center_y:
                            direction = "DOWN"
                            self.crossing_down += 1
                        elif cooldown_passed and previous_y > line_y >= center_y:
                            direction = "UP"
                            self.crossing_up += 1

                        if direction:
                            self.last_cross_frame[track_id] = frame_index
                            self.crossing_events.append({
                                "frame": frame_index,
                                "time_seconds": round(timestamp, 3),
                                "track_id": track_id,
                                "class_id": class_id,
                                "class_name": class_name,
                                "direction": direction,
                                "center_x": center_x,
                                "center_y": center_y,
                            })
                    self.previous_centers[track_id] = (center_x, center_y)

                self.detection_records.append({
                    "frame": frame_index,
                    "time_seconds": round(timestamp, 3),
                    "track_id": track_id,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(float(confidence), 5),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "center_x": center_x, "center_y": center_y,
                })

        self.processed_frames += 1
        metric = {
            "frame": frame_index,
            "time_seconds": round(timestamp, 3),
            "active_tracks": active_tracks,
            "unique_tracks": len(self.unique_track_ids),
            "inference_ms": round(inference_ms, 3),
            "processing_fps": round(processing_fps, 3),
            "crossing_up": self.crossing_up,
            "crossing_down": self.crossing_down,
        }
        self.frame_metrics.append(metric)

        self._draw_hud(annotated, frame_index, active_tracks,
                       len(self.unique_track_ids), processing_fps,
                       self.crossing_up, self.crossing_down,
                       self.config.enable_line_counter)
        metric["class_counts"] = dict(current_class_counts)
        return annotated, metric

    def summary(self) -> dict[str, Any]:
        avg_inference = (self.total_inference_ms / self.processed_frames
                         if self.processed_frames else 0.0)
        unique_by_class = {
            name: len(ids)
            for name, ids in sorted(self.unique_ids_by_class.items(),
                                    key=lambda item: len(item[1]), reverse=True)
        }
        return {
            "model": self.config.model_name,
            "tracker": self.config.tracker,
            "confidence_threshold": self.config.confidence,
            "iou_threshold": self.config.iou,
            "processed_frames": self.processed_frames,
            "unique_tracked_objects": len(self.unique_track_ids),
            "unique_objects_by_class": unique_by_class,
            "crossing_up": self.crossing_up,
            "crossing_down": self.crossing_down,
            "crossing_total": self.crossing_up + self.crossing_down,
            "average_inference_ms": round(avg_inference, 3),
            "total_detection_rows": len(self.detection_records),
        }
