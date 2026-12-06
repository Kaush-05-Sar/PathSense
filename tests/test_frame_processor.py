

import sys
from pathlib import Path

# Add the project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor


video = VideoInput("data/videos/test_video.mp4")
processor = FrameProcessor()

try:
    while True:

        frame, frame_id, timestamp = video.read()

        if frame is None:
            break

        result = processor.process(
            frame,
            frame_id,
            timestamp
        )

        if result is None:
            continue

        processed_frame = result["frame"]

        print(
            f"Frame: {result['frame_id']} | "
            f"Timestamp: {result['timestamp']:.2f}s | "
            f"Shape: {processed_frame.shape}"
        )

        import cv2
        cv2.imshow("PathSense - Processed Frame", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    video.release()
