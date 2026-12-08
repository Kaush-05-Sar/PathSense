# PathSense

**Real-Time AI Navigation Assistance for Visually Impaired Individuals**

PathSense is an experimental computer-vision and deep-learning navigation assistant that analyzes a live webcam or video stream, identifies walkable paths and obstacles, prioritizes the nearest hazards, and delivers immediate, interruptible spoken alerts.

---

## Key Features

- **Walkable Surface & Structural Segmentation:** Identifies `road`, `sidewalk`, `path`, and `floor` regions plus `wall`, `building`, `fence`, `railing`, and `column` barriers using SegFormer (`nvidia/segformer-b0-finetuned-ade-512-512`) upscaled to `640x640`.
- **Wall, Turn & Corner Detection:** Uses semantic barrier/walkable geometry and vertical edge cues (`StructureAnalyzer`) to detect blocking/side walls, upcoming turns (`left_turn`, `right_turn`, `turn_ahead`, `dead_end`), and convex/concave corners.
- **Object Detection & Tracking:** Detects and tracks 16 navigation-relevant classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `bench`, `chair`, `traffic light`, `stop sign`, etc.) using YOLOv8n + ByteTrack.
- **Stair Detection:** Detects ascending (`upstair`) and descending (`downstair`) stairs using a custom-trained YOLOv8 model.
- **Improved Surface Hazard Detection:** Detects `pothole` and `crack` road damage cues using a fine-tuned YOLOv8 model (`imgsz=640`, aspect-preserving training) filtered by walkable surface overlap and corridor position.
- **Distance Estimation in Feet:** Estimates user-to-obstacle distance in feet (`DepthEstimator`) using calibrated ground-plane pinhole geometry and object height priors for objects, stairs, surface hazards, walls, turns, and corners.
- **Free-Space & Path-Obstacle Reasoning:** Subtracts tracked obstacles from the walkable mask to estimate a smoothed walkable corridor (`left`, `straight`, `right`) and classifies obstacles as `blocking`, `near_path`, or `outside_path`.
- **Real-Time Async Webcam Pipeline:** Uses a threaded latest-frame webcam reader (`VideoInput`) and an asynchronous `PerceptionWorker` so the display stays smooth without frame-buffer lag.
- **Nearest-Obstacle Interruptible Audio Alerts:** Uses a persistent Windows `System.Speech` TTS process to immediately announce the nearest-proximity obstacle with distance in feet (e.g., `5.5 feet`, `12 feet`), side (`beside you on the left/right`, `on your left/right`, `in front`), and motion (`approaching`, `moving away`, `moving left/right`, `stationary`), along with spoken alerts for stairs, potholes/cracks, walls, turns, and corners. When an obstacle leaves the frame, its alert is cancelled immediately to focus on the next nearest hazard.

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Deep Learning | PyTorch, TorchVision |
| Object Detection & Tracking | Ultralytics YOLOv8 + ByteTrack (`lap`) |
| Semantic Segmentation | HuggingFace Transformers (SegFormer) |
| Computer Vision | OpenCV |
| Audio Alerts | Windows `System.Speech` (via persistent PowerShell) / `pyttsx3` |

---

## Architecture

```text
Webcam / Video Input (input/camera_input.py, input/frame_processor.py)
        │
        ▼
Perception Layer (async PerceptionWorker for webcam)
  ├── ObjectTracker        (perception/object_tracker.py)
  ├── PathSegmenter        (perception/path_segmenter.py)
  ├── StairDetector        (perception/stair_detector.py)
  ├── SurfaceHazardDetector(perception/surface_hazard_detector.py)
  ├── DepthEstimator       (perception/depth_estimator.py)
  └── StructureAnalyzer    (perception/structure_analyzer.py)
        │
        ▼
Reasoning Layer
  ├── FreeSpaceAnalyzer    (reasoning/free_space_analyzer.py)
  ├── PathObstacleAnalyzer (reasoning/path_obstacle_analyzer.py)
  ├── SpatialAnalyzer      (reasoning/spatial_analyzer.py)
  ├── MotionAnalyzer       (reasoning/motion_analyzer.py)
  ├── SceneBuilder         (reasoning/scene_builder.py)
  └── HazardPrioritizer    (reasoning/hazard_prioritizer.py)
        │
        ▼
Audio & Visualization Layer
  ├── WarningGenerator     (audio/warning_generator.py)
  ├── AlertManager         (audio/alert_manager.py)
  ├── SpeechWorker         (audio/speech_worker.py)
  ├── TTSEngine            (audio/tts_engine.py)
  └── OpenCV HUD           (app.py)
```

---

## Project Structure

```text
PathSense/
├── audio/                  # Warning generation, cooldowns, async TTS worker
├── data/                   # Sample video and YOLO training/eval datasets
├── input/                  # Threaded webcam / video reader & frame processor
├── perception/             # YOLOv8 trackers/detectors & SegFormer segmenter
├── reasoning/              # Spatial, motion, corridor, and hazard scoring
├── runs/                   # Trained weights & evaluation plots
├── tests/                  # Module-level verification scripts
├── app.py                  # Main real-time application entry point
├── evaluate_stair_model.py # Validation script for stair detector
├── evaluate_surface_model.py # Test-split evaluation for surface hazards
└── requirements.txt        # Python dependencies
```

---

## Installation (Windows)

1. **Navigate to the project directory:**
   ```powershell
   cd PathSense
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   > If PowerShell blocks `Activate.ps1`, run:
   > `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
   >
   > In VS Code / Cursor, also set **`Python: Select Interpreter`** to `.\.venv\Scripts\python.exe` so the IDE **Run** button uses `.venv`.

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Model weights:**
   - `yolov8n.pt` is included in the project root.
   - Custom weights are expected at:
     - `runs/detect/runs/stair/yolov8n_stairs/weights/best.pt`
     - `runs/detect/surface_hazards/yolov8n_pothole_crack_v3/weights/best.pt` (falls back to `v2` / `yolov8n_pothole_crack` if absent)
   - `nvidia/segformer-b0-finetuned-ade-512-512` downloads automatically from HuggingFace on first run.

---

## Running PathSense

**Live webcam (default camera index `0`):**
```powershell
.\.venv\Scripts\python.exe app.py
```

**On a video file:**
```powershell
.\.venv\Scripts\python.exe app.py data/videos/test_video.mp4
```

Press **`Q`** in the `"PathSense"` window to exit.

---

## Verifying Detections & Evaluating Models

### Visual Overlay Legend (`PathSense` Window)
- **Green overlay:** Walkable surface (`road`, `sidewalk`, `path`, `floor`)
- **Yellow/cyan overlay:** Free space after subtracting obstacles
- **Blue lines & red centerline:** Estimated walkable corridor
- **Bounding boxes:**
  - Tracked objects with `ID` and corridor relation (`BLOCKING`, `NEAR_PATH`, `OUTSIDE_PATH`)
  - Hazard priority border (`Red` = `HIGH`, `Orange` = `MEDIUM`, `Yellow` = `LOW`)
  - Stairs (`POSSIBLE ASCENDING STAIRS` / `POSSIBLE DESCENDING STAIRS`)
  - Surface hazards (`POSSIBLE POTHOLE` / `POSSIBLE CRACK`)

### Quantitative Model Evaluation
```powershell
.\.venv\Scripts\python.exe evaluate_stair_model.py
.\.venv\Scripts\python.exe evaluate_surface_model.py
```

### Component Tests
```powershell
.\.venv\Scripts\python.exe tests/test_upgrades.py
.\.venv\Scripts\python.exe tests/test_hazard_prioritizer.py
.\.venv\Scripts\python.exe tests/test_motion_analyzer.py
.\.venv\Scripts\python.exe tests/test_warning_system.py
.\.venv\Scripts\python.exe tests/test_object_tracker.py
.\.venv\Scripts\python.exe test_path_segmenter.py
```

---

## Important Safety Notice

PathSense is an experimental assistive technology prototype. It does not guarantee hazard detection and must not replace a white cane, guide dog, or established mobility assistance.
