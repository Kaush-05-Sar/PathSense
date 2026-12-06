
import sys
from pathlib import Path
import cv2

# Add project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor
from perception.object_detector import ObjectDetector


def main():

    video = VideoInput("data/videos/test_video.mp4")
    processor = FrameProcessor()
    detector = ObjectDetector()

    try:
        while True:

            frame, frame_id, timestamp = video.read()

            if frame is None:
                break

            processed = processor.process(
                frame,
                frame_id,
                timestamp
            )

            if processed is None:
                continue

            frame_rgb = processed["frame"]

            # Detect objects.
            detections = detector.detect(frame_rgb)

            print(
                f"\nFrame: {frame_id} | "
                f"Timestamp: {timestamp:.2f}s"
            )

            for detection in detections:
                print(
                    f"Object: {detection['label']} | "
                    f"Confidence: "
                    f"{detection['confidence']:.2f} | "
                    f"Bounding Box: {detection['bbox']}"
                )

            # Draw detections.
            display_frame = detector.draw_detections(
                frame_rgb,
                detections
            )

            cv2.imshow(
                "PathSense - YOLO Object Detection",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        video.release()


if __name__ == "__main__":
    main()
