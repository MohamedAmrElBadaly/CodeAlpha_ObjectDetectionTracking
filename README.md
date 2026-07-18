# VisionTrack AI — Object Detection and Multi-Object Tracking

A complete real-time computer vision project developed for the **CodeAlpha Artificial Intelligence Internship**.

The system uses a pre-trained **Ultralytics YOLO26** model to detect objects and applies modern multi-object tracking algorithms to maintain persistent IDs across video frames.

## CodeAlpha Task Requirements

| Requirement | Implementation |
|---|---|
| Real-time webcam or video input | Uploaded-video dashboard and live webcam script |
| Pre-trained detection model | YOLO26 / YOLO11 |
| Process every frame | OpenCV frame-by-frame processing |
| Draw bounding boxes | Custom boxes, class labels, confidence, and center points |
| Object tracking | BoT-SORT, ByteTrack, Deep OC-SORT, OC-SORT, FastTracker, or TrackTrack |
| Tracking IDs | Persistent ID displayed above every tracked object |
| Real-time output | Live Streamlit preview and OpenCV webcam window |

## Advanced Features

- Persistent tracking IDs
- Movement trajectory trails
- Selectable tracking algorithm
- Confidence and IoU controls
- Selectable object classes
- CPU/GPU selection
- Horizontal line-crossing counter
- Crossing direction: UP / DOWN
- Unique-object counts by class
- Live active-track analytics
- Processing FPS and inference-time metrics
- Browser-compatible annotated MP4 export
- Complete detection log as CSV
- Line-crossing event log as CSV
- Frame-level performance metrics
- JSON summary report
- 500 MB video upload limit
- Automatic H.264 conversion when available
- Real-time webcam mode with optional recording and screenshots

## Project Structure

```text
CodeAlpha_ObjectDetectionTracking/
├── app.py
├── webcam_tracking.py
├── src/
│   ├── __init__.py
│   ├── tracker_engine.py
│   └── video_utils.py
├── .streamlit/
│   └── config.toml
├── assets/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── requirements.txt
├── run_app.bat
├── run_webcam.bat
├── README.md
└── .gitignore
```

## Installation

Python 3.10–3.12 is recommended.

```bash
pip install -r requirements.txt
```

The selected YOLO model weights are downloaded automatically during the first run.

## Run the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

On Windows, you can also double-click:

```text
run_app.bat
```

### Dashboard Workflow

1. Upload an MP4, AVI, MOV, MKV, MPEG, or MPG video.
2. Select the YOLO model.
3. Select a tracker.
4. Adjust confidence, IoU, classes, trails, and line position.
5. Click **Start Detection & Tracking**.
6. Review the annotated video and analytics.
7. Download the video, CSV logs, and JSON summary.

## Run Real-Time Webcam Tracking

```bash
python webcam_tracking.py
```

Controls:

- Press **Q** to quit.
- Press **S** to save a screenshot.

Record the webcam session:

```bash
python webcam_tracking.py --record
```

Use ByteTrack:

```bash
python webcam_tracking.py --tracker bytetrack.yaml
```

Use Deep OC-SORT:

```bash
python webcam_tracking.py --tracker deepocsort.yaml
```

Force CPU:

```bash
python webcam_tracking.py --device cpu
```

Try another camera:

```bash
python webcam_tracking.py --camera 1
```

## Tracker Selection Guide

- **BoT-SORT:** Recommended general option, especially for moving cameras.
- **ByteTrack:** Fastest and simplest option for lower-end hardware.
- **Deep OC-SORT:** Stronger ID consistency in crowded scenes.
- **OC-SORT:** Useful for abrupt and non-linear movement.
- **FastTracker:** Designed for partial occlusion scenarios.
- **TrackTrack:** Uses multiple association cues for difficult tracking scenes.

## Suggested Test Videos

The best demonstrations contain:

- People walking across the frame
- Road traffic with cars, buses, and motorcycles
- Crowded indoor or outdoor scenes
- Moving objects crossing the yellow counting line
- Temporary occlusions where IDs should remain stable

## Troubleshooting

### Processing is slow

- Select **YOLO26 Nano**.
- Select **ByteTrack**.
- Use image size `416` or `512`.
- Process a shorter or lower-resolution video.
- Select GPU 0 only when a compatible GPU is configured.

### The output video does not play in the browser

The application attempts H.264 conversion automatically. The raw OpenCV MP4 is used as a fallback when conversion is unavailable.

### The webcam does not open

Close Teams, Zoom, Camera, OBS, or other applications using the webcam. Then try:

```bash
python webcam_tracking.py --camera 1
```

### No objects are detected

Lower the confidence threshold or confirm that the selected class filter matches objects in the video.

## Repository Name

Use this exact GitHub repository name:

```text
CodeAlpha_ObjectDetectionTracking
```

## Developer

**Mohamed Amr Elbadaly**

CodeAlpha Artificial Intelligence Internship Project
