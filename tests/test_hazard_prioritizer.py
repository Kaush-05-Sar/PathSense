
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor
from perception.object_tracker import ObjectTracker
from reasoning.spatial_analyzer import SpatialAnalyzer
from reasoning.motion_analyzer import MotionAnalyzer
from reasoning.hazard_prioritizer import HazardPrioritizer


def main():

    video = VideoInput("data/videos/test_video.mp4")

    processor = FrameProcessor()
    tracker = ObjectTracker()
    spatial_analyzer = SpatialAnalyzer()
    motion_analyzer = MotionAnalyzer()
    hazard_prioritizer = HazardPrioritizer()

    try:
        while True:

            frame, frame_id, timestamp = video.read()

            if frame is None:
                break

            processed = processor.process(
                frame, frame_id, timestamp
            )

            if processed is None:
                continue

            frame_rgb = processed["frame"]

            tracked_objects = tracker.track(frame_rgb)

            spatial_objects = spatial_analyzer.analyze(
                tracked_objects,
                frame_rgb.shape
            )

            motion_objects = motion_analyzer.analyze(
                spatial_objects,
                timestamp
            )

            prioritised_objects = hazard_prioritizer.analyze(
                motion_objects,
                frame_rgb.shape,
                timestamp
            )

            print(
                f"\nFrame: {frame_id} | "
                f"Timestamp: {timestamp:.2f}s"
            )

            for obj in prioritised_objects:

                print(
                    f"ID: {obj['track_id']} | "
                    f"Object: {obj['label']} | "
                    f"Position: {obj['horizontal_position']} | "
                    f"Motion: {obj['motion_status']} | "
                    f"Hazard Score: {obj['hazard_score']} | "
                    f"Priority: {obj['priority']}"
                )

    finally:
        video.release()


if __name__ == "__main__":
    main()
