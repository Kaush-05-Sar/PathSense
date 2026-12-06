
# PathSense
### Intelligent Navigation Assistance for Visually Impaired Individuals

PathSense is an AI-powered navigation assistance system designed to help visually impaired individuals understand their surrounding walking environment.

The system uses computer vision and deep learning to identify potential walking hazards, detect stairs, analyze walkable surfaces, and provide audio-based warnings.

## Key Features

- **Walkable Surface Segmentation:** Identifies roads, sidewalks, paths, and floors using SegFormer.
- **Stair Detection:** Detects upward and downward stairs using a custom-trained YOLOv8 model.
- **Surface Hazard Detection:** Experimental detection of potholes and cracks.
- **Object Detection and Tracking:** Identifies and tracks relevant objects in the environment.
- **Free-Space Analysis:** Estimates a potentially walkable corridor from the camera view.
- **Audio Alerts:** Provides spoken warnings through text-to-speech.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Object Detection | YOLOv8 |
| Semantic Segmentation | SegFormer |
| Computer Vision | OpenCV |
| Audio Assistance | Text-to-Speech |
| Frontend | React (planned) |
| Backend API | FastAPI (planned) |

## Project Architecture

```text
Camera Input
     |
Frame Processing
     |
Perception Layer
     |
     +-- Object Detection
     +-- Stair Detection
     +-- Surface Segmentation
     +-- Surface Hazard Detection
     |
Reasoning Layer
     |
     +-- Spatial Analysis
     +-- Free-Space Analysis
     +-- Path Obstacle Analysis
     +-- Hazard Prioritization
     |
Audio Assistance
     |
Voice-Based Warnings
```

## Project Structure

```text
PathSense/
├── audio/
├── input/
├── perception/
├── reasoning/
├── tests/
├── app.py
├── config.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PathSense
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download or configure the required trained model weights and datasets separately. They are not included in this repository.

## Running PathSense

```bash
python app.py
```

## Development Status

PathSense is an ongoing prototype.

Current development includes:
- Camera-based perception.
- Walkable surface segmentation.
- Stair detection.
- Experimental pothole and crack detection.
- Free-space and corridor analysis.
- Audio warning generation.

A React web frontend and FastAPI integration are planned.

## Important Safety Notice

PathSense is an experimental assistive technology prototype. It does not guarantee hazard detection and must not replace a white cane, guide dog, or established mobility assistance.

## License

To be decided.
