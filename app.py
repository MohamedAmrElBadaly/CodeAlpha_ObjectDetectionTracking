from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.tracker_engine import TrackingConfig, TrackingSession
from src.video_utils import create_mp4_writer, read_video_metadata, transcode_to_h264

st.set_page_config(page_title="VisionTrack AI", page_icon="🎯", layout="wide",
                   initial_sidebar_state="expanded")

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

MODEL_OPTIONS = {
    "YOLO26 Nano — fastest, recommended": "yolo26n.pt",
    "YOLO26 Small — higher accuracy": "yolo26s.pt",
    "YOLO11 Nano — compatibility option": "yolo11n.pt",
}

TRACKER_OPTIONS = {
    "BoT-SORT — moving cameras / balanced": "botsort.yaml",
    "ByteTrack — fastest baseline": "bytetrack.yaml",
    "Deep OC-SORT — crowded scenes / ID stability": "deepocsort.yaml",
    "OC-SORT — abrupt or non-linear motion": "ocsort.yaml",
    "FastTracker — frequent partial occlusion": "fasttrack.yaml",
    "TrackTrack — multi-cue association": "tracktrack.yaml",
}

st.markdown("""
<style>
.block-container {max-width: 1450px; padding-top: 1.3rem;}
.hero {padding:1.7rem 2rem;border-radius:24px;border:1px solid rgba(120,130,255,.25);
background:radial-gradient(circle at 5% 15%,rgba(85,95,255,.20),transparent 30%),
radial-gradient(circle at 92% 75%,rgba(0,210,180,.14),transparent 32%),rgba(20,25,38,.72);
margin-bottom:1.25rem}.hero h1{font-size:3rem;margin:0 0 .35rem}.hero p{color:#b4bccb;font-size:1.05rem;margin:0}
.badge{display:inline-block;margin-top:.85rem;padding:.28rem .68rem;border-radius:999px;
border:1px solid rgba(50,220,165,.40);background:rgba(50,220,165,.10);font-size:.85rem}
div[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.20);padding:13px;border-radius:15px}
.footer{text-align:center;color:#8e98aa;padding:1.5rem 0 .4rem;font-size:.86rem}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero"><h1>🎯 VisionTrack AI</h1>
<p>Real-time object detection, persistent tracking IDs, movement trails,
line-crossing analytics, and exportable tracking intelligence.</p>
<span class="badge">● YOLO26 Multi-Object Tracking</span></div>
""", unsafe_allow_html=True)

if "tracking_result" not in st.session_state:
    st.session_state.tracking_result = None


def clear_previous_result() -> None:
    st.session_state.tracking_result = None


with st.sidebar:
    st.title("⚙️ Tracking Control")
    st.caption("Configure detection and multi-object tracking.")

    model_label = st.selectbox("Detection model", list(MODEL_OPTIONS))
    model_name = MODEL_OPTIONS[model_label]
    tracker_label = st.selectbox("Tracking algorithm", list(TRACKER_OPTIONS),
        help="BoT-SORT is a strong default. ByteTrack is the lightest option.")
    tracker_name = TRACKER_OPTIONS[tracker_label]

    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
    iou_threshold = st.slider("IoU threshold", 0.20, 0.90, 0.50, 0.05)
    image_size = st.select_slider("Inference image size",
        options=[416, 512, 640, 768, 960], value=640,
        help="Higher values may help small objects but require more processing.")
    device_label = st.selectbox("Compute device", ["Auto", "CPU", "GPU 0"])
    device = {"Auto": None, "CPU": "cpu", "GPU 0": "0"}[device_label]

    st.markdown("### Object Classes")
    track_all = st.toggle("Track all 80 COCO classes", value=True)
    selected_classes: list[str] = []
    if not track_all:
        selected_classes = st.multiselect("Classes to track", COCO_CLASSES,
            default=["person", "car", "bus", "truck", "bicycle", "motorcycle"])
    class_ids = None if track_all else [COCO_CLASSES.index(x) for x in selected_classes]

    st.markdown("### Visual Analytics")
    show_trails = st.toggle("Draw movement trails", value=True)
    trail_length = st.slider("Trail length", 10, 100, 35, 5)
    line_counter = st.toggle("Enable line-crossing counter", value=True)
    line_position = st.slider("Counting-line position", 0.20, 0.85, 0.60, 0.05,
                              disabled=not line_counter)
    preview_every = st.slider("Live-preview update interval", 1, 20, 5,
        help="A larger interval can make processing faster.")
    st.markdown("---")
    st.info("For true real-time webcam tracking, run:\n\n`python webcam_tracking.py`")
    st.caption("Developed by Mohamed Amr Elbadaly")

uploaded = st.file_uploader("Upload a video for detection and tracking",
    type=["mp4", "avi", "mov", "mkv", "mpeg", "mpg"], on_change=clear_previous_result)

if uploaded:
    input_col, settings_col = st.columns([2, 1])
    with input_col:
        st.subheader("📹 Input Video")
        st.video(uploaded)
    with settings_col:
        st.subheader("Selected Pipeline")
        st.write(f"**Model:** `{model_name}`")
        st.write(f"**Tracker:** `{tracker_name}`")
        st.write(f"**Confidence:** `{confidence:.2f}`")
        st.write(f"**IoU:** `{iou_threshold:.2f}`")
        st.write("**Classes:** " + ("All COCO classes" if track_all else ", ".join(selected_classes)))
        st.write(f"**Movement trails:** {'Enabled' if show_trails else 'Disabled'}")
        st.write(f"**Line counter:** {'Enabled' if line_counter else 'Disabled'}")

    can_process = track_all or bool(selected_classes)
    if not can_process:
        st.warning("Select at least one class or enable all classes.")

    if st.button("🚀 Start Detection & Tracking", type="primary",
                 use_container_width=True, disabled=not can_process):
        work_dir = Path(tempfile.mkdtemp(prefix="visiontrack_"))
        suffix = Path(uploaded.name).suffix.lower() or ".mp4"
        input_path = work_dir / f"input{suffix}"
        raw_output = work_dir / "tracked_raw.mp4"
        h264_output = work_dir / "tracked_h264.mp4"
        csv_path = work_dir / "tracking_detections.csv"
        events_path = work_dir / "crossing_events.csv"
        metrics_path = work_dir / "frame_metrics.csv"
        summary_path = work_dir / "tracking_summary.json"
        input_path.write_bytes(uploaded.getvalue())

        status = st.status("Preparing the tracking pipeline...", expanded=True)
        progress = st.progress(0)
        preview = st.empty()

        try:
            metadata = read_video_metadata(input_path)
            fps = float(metadata["fps"])
            width, height = int(metadata["width"]), int(metadata["height"])
            total_frames = int(metadata["frame_count"])
            status.write(f"Video: {width}×{height} · {fps:.2f} FPS · {total_frames:,} frames")
            status.write("Loading detection model and tracker...")

            config = TrackingConfig(model_name=model_name, tracker=tracker_name,
                confidence=confidence, iou=iou_threshold, image_size=image_size,
                class_ids=class_ids, device=device, show_trails=show_trails,
                trail_length=trail_length, enable_line_counter=line_counter,
                line_position=line_position)
            session = TrackingSession(config)

            capture = cv2.VideoCapture(str(input_path))
            if not capture.isOpened():
                raise RuntimeError("OpenCV could not open the uploaded video.")
            writer = create_mp4_writer(raw_output, fps, width, height)

            status.write("Tracking objects frame by frame...")
            start = time.perf_counter()
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                processing_fps = frame_index / max(time.perf_counter() - start, 1e-9)
                annotated, _ = session.process_frame(frame, frame_index, fps, processing_fps)
                writer.write(annotated)
                if frame_index == 1 or frame_index % preview_every == 0:
                    preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Live tracking preview · Frame {frame_index:,}",
                        use_container_width=True)
                if total_frames > 0:
                    progress.progress(min(frame_index / total_frames, 1.0))

            capture.release()
            writer.release()
            elapsed = time.perf_counter() - start
            average_fps = frame_index / max(elapsed, 1e-9)

            status.write("Encoding browser-compatible output video...")
            final_video = transcode_to_h264(raw_output, h264_output)

            detection_columns = [
                "frame", "time_seconds", "track_id", "class_id", "class_name",
                "confidence", "x1", "y1", "x2", "y2", "center_x", "center_y",
            ]
            event_columns = [
                "frame", "time_seconds", "track_id", "class_id", "class_name",
                "direction", "center_x", "center_y",
            ]
            metric_columns = [
                "frame", "time_seconds", "active_tracks", "unique_tracks",
                "inference_ms", "processing_fps", "crossing_up", "crossing_down",
            ]
            detections_df = pd.DataFrame(
                session.detection_records, columns=detection_columns
            )
            events_df = pd.DataFrame(
                session.crossing_events, columns=event_columns
            )
            frame_metrics_df = pd.DataFrame(
                session.frame_metrics, columns=metric_columns
            )
            detections_df.to_csv(csv_path, index=False)
            events_df.to_csv(events_path, index=False)
            frame_metrics_df.to_csv(metrics_path, index=False)

            summary = session.summary()
            summary.update({
                "source_filename": uploaded.name,
                "source_fps": round(fps, 3), "source_width": width,
                "source_height": height, "source_frames": total_frames,
                "source_duration_seconds": round(float(metadata["duration_seconds"]), 3),
                "processing_elapsed_seconds": round(elapsed, 3),
                "average_processing_fps": round(average_fps, 3),
                "output_video": final_video.name,
                "file_sha256": hashlib.sha256(uploaded.getvalue()).hexdigest(),
            })
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            st.session_state.tracking_result = {
                "video_path": str(final_video), "csv_path": str(csv_path),
                "events_path": str(events_path), "metrics_path": str(metrics_path),
                "summary_path": str(summary_path), "summary": summary,
            }
            progress.progress(1.0)
            status.update(label="Tracking completed successfully",
                          state="complete", expanded=False)
            st.success(f"Processed {frame_index:,} frames at {average_fps:.2f} FPS.")
        except Exception as exc:
            status.update(label="Processing failed", state="error", expanded=True)
            st.error("Try ByteTrack, YOLO26 Nano, a smaller video, or CPU mode.")
            st.exception(exc)

result = st.session_state.tracking_result
if result:
    summary = result["summary"]
    st.markdown("---")
    st.header("📊 Tracking Results")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Unique Track IDs", summary["unique_tracked_objects"])
    m2.metric("Crossing Up", summary["crossing_up"])
    m3.metric("Crossing Down", summary["crossing_down"])
    m4.metric("Average FPS", summary["average_processing_fps"])
    m5.metric("Inference", f'{summary["average_inference_ms"]:.1f} ms')

    video_path = Path(result["video_path"])
    st.subheader("🎬 Annotated Output")
    st.video(video_path)

    unique_by_class = summary.get("unique_objects_by_class", {})
    if unique_by_class:
        class_df = pd.DataFrame([{"Object Class": k, "Unique Tracked Objects": v}
                                 for k, v in unique_by_class.items()])
        class_df = class_df.sort_values("Unique Tracked Objects", ascending=False)
        chart_col, table_col = st.columns([2, 1])
        with chart_col:
            st.subheader("Unique Objects by Class")
            st.bar_chart(class_df.set_index("Object Class")["Unique Tracked Objects"])
        with table_col:
            st.subheader("Class Summary")
            st.dataframe(class_df, hide_index=True, use_container_width=True)

    metrics_df = pd.read_csv(result["metrics_path"])
    if not metrics_df.empty:
        st.subheader("Tracking Timeline")
        st.line_chart(metrics_df.set_index("time_seconds")[["active_tracks", "unique_tracks"]])

    events_df = pd.read_csv(result["events_path"])
    with st.expander("🚦 Line-Crossing Events"):
        if events_df.empty:
            st.info("No tracked object crossed the configured line.")
        else:
            st.dataframe(events_df, hide_index=True, use_container_width=True)

    detections_df = pd.read_csv(result["csv_path"])
    with st.expander("🔎 Detection & Tracking Log"):
        if detections_df.empty:
            st.info("No objects passed the confidence threshold.")
        else:
            st.dataframe(detections_df.head(1000), hide_index=True,
                         use_container_width=True)
            if len(detections_df) > 1000:
                st.caption(f"Showing 1,000 of {len(detections_df):,} rows. Download the CSV for all rows.")

    st.subheader("⬇️ Export Results")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button("Tracked Video", video_path.read_bytes(),
                           "VisionTrack_AI_output.mp4", "video/mp4",
                           use_container_width=True)
    with d2:
        st.download_button("Detection CSV", Path(result["csv_path"]).read_bytes(),
                           "tracking_detections.csv", "text/csv",
                           use_container_width=True)
    with d3:
        st.download_button("Crossing Events CSV", Path(result["events_path"]).read_bytes(),
                           "crossing_events.csv", "text/csv",
                           use_container_width=True)
    with d4:
        st.download_button("Summary JSON", Path(result["summary_path"]).read_bytes(),
                           "tracking_summary.json", "application/json",
                           use_container_width=True)
    with st.expander("Complete Run Summary"):
        st.json(summary)

st.markdown('<div class="footer">CodeAlpha Artificial Intelligence Internship Project | '
            'Developed by Mohamed Amr Elbadaly</div>', unsafe_allow_html=True)
