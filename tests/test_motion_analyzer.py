
import sys
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor
from perception.object_tracker import ObjectTracker
from reasoning.spatial_analyzer import SpatialAnalyzer
from reasoning.motion_analyzer import MotionAnalyzer


def main():

    video = VideoInput("data/videos/test_video.mp4")

    processor = FrameProcessor()
    tracker = ObjectTracker()
    spatial_analyzer = SpatialAnalyzer()
    motion_analyzer = MotionAnalyzer()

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

            # Stage 1: Object tracking
            tracked_objects = tracker.track(frame_rgb)

            # Stage 2: Spatial analysis
            spatial_objects = spatial_analyzer.analyze(
                tracked_objects,
                frame_rgb.shape
            )

            # Stage 3: Motion analysis
            motion_objects = motion_analyzer.analyze(
                spatial_objects,
                timestamp
            )

            print(
                f"\nFrame: {frame_id} | "
                f"Timestamp: {timestamp:.2f}s"
            )

            for obj in motion_objects:

                print(
                    f"ID: {obj['track_id']} | "
                    f"Object: {obj['label']} | "
                    f"Position: {obj['horizontal_position']} | "
                    f"Motion: {obj['motion_status']} | "
                    f"Direction: {obj['motion_direction']} | "
                    f"Speed: {obj['image_speed_px_s']} px/s"
                )

    finally:
        video.release()


if __name__ == "__main__":
    main()
