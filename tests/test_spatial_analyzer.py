
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor
from perception.object_tracker import ObjectTracker
from reasoning.spatial_analyzer import SpatialAnalyzer


def main():

    video = VideoInput("data/videos/test_video.mp4")
    processor = FrameProcessor()
    tracker = ObjectTracker()
    analyzer = SpatialAnalyzer()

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

            # Stage 1: Track detected objects.
            tracked_objects = tracker.track(frame_rgb)

            # Stage 2: Analyse their spatial positions.
            spatial_objects = analyzer.analyze(
                tracked_objects,
                frame_rgb.shape
            )

            print(
                f"\nFrame: {frame_id} | "
                f"Timestamp: {timestamp:.2f}s"
            )

            for obj in spatial_objects:

                print(
                    f"ID: {obj['track_id']} | "
                    f"Object: {obj['label']} | "
                    f"Horizontal: {obj['horizontal_position']} | "
                    f"Vertical: {obj['vertical_position']} | "
                    f"Relative Size: {obj['relative_size']}"
                )

    finally:
        video.release()


if __name__ == "__main__":
    main()
