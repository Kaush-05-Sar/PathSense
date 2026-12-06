
import sys
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor
from perception.object_tracker import ObjectTracker


def main():

    video = VideoInput("data/videos/test_video.mp4")
    processor = FrameProcessor()
    tracker = ObjectTracker()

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

            tracked_objects = tracker.track(frame_rgb)

            print(
                f"\nFrame: {frame_id} | "
                f"Timestamp: {timestamp:.2f}s"
            )

            for obj in tracked_objects:

                print(
                    f"ID: {obj['track_id']} | "
                    f"Object: {obj['label']} | "
                    f"Confidence: {obj['confidence']:.2f} | "
                    f"Position: {obj['bbox']}"
                )

            display_frame = tracker.draw_tracks(
                frame_rgb,
                tracked_objects
            )

            cv2.imshow(
                "PathSense - Object Tracking",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        video.release()


if __name__ == "__main__":
    main()
