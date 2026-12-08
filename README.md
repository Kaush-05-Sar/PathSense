![PathSense Banner](assets/banner.jpg)

# 🧭 PathSense
### Real-Time AI Navigation Assistance for Visually Impaired Individuals

**PathSense** is an AI-powered computer vision and deep learning navigation assistant that analyzes live camera feeds (on **PC** or **Phone**), identifies walkable paths and hazards, estimates distances in **feet**, and delivers immediate, sequential spoken alerts.

---

## 🎯 What PathSense Can Detect

### 1. 🚶 Objects & Obstacles (16 Classes — YOLOv8n + ByteTrack)
- **People & Vehicles:** `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`
- **Street & Sidewalk:** `traffic light`, `fire hydrant`, `stop sign`, `parking meter`, `bench`
- **Indoor / Personal:** `chair`, `potted plant`, `backpack`, `handbag`, `suitcase`
- **Per-object intelligence:** Distance in **feet**, side (`in front`, `on your left/right`, `beside you`), motion (`approaching`, `moving away`, `moving left/right`, `stationary`), and corridor relation (`blocking`, `near_path`, `outside_path`).

### 2. 🛣️ Walkable Surfaces & Corridor (SegFormer + Free-Space Analyzer)
- **Walkable classes:** `road`, `sidewalk`, `path`, `floor`
- **Safe walking direction:** `left`, `straight`, or `right`

### 3. 🪜 Stairs (Custom YOLOv8)
- **Ascending stairs** (`upstair`)
- **Descending stairs** (`downstair`)

### 4. ⚠️ Surface Hazards (Custom YOLOv8)
- **Potholes** (`pothole`)
- **Road cracks** (`crack`)

### 5. 🧱 Walls, Corners & Turns (Structure Analyzer)
- **Walls / barriers** (blocking ahead or to the side)
- **Wall corners**
- **Path turns** (`left_turn`, `right_turn`, `dead_end`)

### 6. 🚦 Traffic & Crossing Cues (Phone App)
- **Traffic light state:** `red`, `yellow`, `green`
- **Crosswalks:** Zebra crossing stripes (`CROSSWALK`)

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| 🐍 Language | Python 3.13 |
| 🧠 Deep Learning | PyTorch, TorchVision |
| 📦 Object Detection & Tracking | Ultralytics YOLOv8 + ByteTrack (`lap`) |
| 🗺️ Semantic Segmentation | HuggingFace Transformers (SegFormer) |
| 👁️ Computer Vision | OpenCV |
| 🔊 Voice Alerts | Windows `System.Speech` (PC) / Web Speech API (Phone) |
| 📱 Mobile App Backend | FastAPI + Uvicorn (HTTPS) + Installable PWA |

---

## ⚙️ Setup (Windows)

1. **Clone & open the project folder:**
   ```powershell
   cd PathSense
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   > 💡 If PowerShell blocks `Activate.ps1`, run:
   > `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
   >
   > In VS Code / Cursor, set **`Python: Select Interpreter`** to `.\.venv\Scripts\python.exe`.

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## 📱 How to Use on Your Phone (Portable Mode)

1. Connect your **laptop and phone to the same Wi-Fi** (or your phone's hotspot).
2. Double-click **`Start_PathSense_Phone.bat`** (no terminal or code editor needed).
3. Wait until it prints your local URL, e.g.:
   ```text
   Open on your phone: https://<LAN_IP>:8000
   ```
4. Open that URL in **Chrome (Android)** or **Safari (iPhone)** and accept the local self-signed certificate warning once.
5. *(Optional)* Tap **"Add to Home Screen"** to install **PathSense** as a standalone phone app.
6. Tap **Start Navigation** — your phone's rear camera streams frames and speaks alerts through your phone speaker or Bluetooth earbuds.

---

## 💻 How to Use on PC

**Live webcam (default camera `0`):**
```powershell
.\.venv\Scripts\python.exe app.py
```

**On a test video:**
```powershell
.\.venv\Scripts\python.exe app.py data/videos/test_video.mp4
```

Press **`Q`** in the `"PathSense"` window to exit.

---

## 🧪 Evaluation & Component Tests

```powershell
# Quantitative model evaluation
.\.venv\Scripts\python.exe evaluate_stair_model.py
.\.venv\Scripts\python.exe evaluate_surface_model.py

# Component tests
.\.venv\Scripts\python.exe tests/test_hazard_prioritizer.py
.\.venv\Scripts\python.exe tests/test_motion_analyzer.py
.\.venv\Scripts\python.exe tests/test_warning_system.py
```

---

## ⚠️ Important Safety Notice

PathSense is an experimental assistive technology prototype. It does not guarantee hazard detection and must not replace a white cane, guide dog, or established mobility assistance.
