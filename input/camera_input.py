
import cv2
import time
import sys
from pathlib import Path


class VideoInput:

    def __init__(self, source):

        # Open video file or webcam
        self.capture = cv2.VideoCapture(source)

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Could not open video source: {source}"
            )

        self.frame_id = 0
        self.start_time = time.perf_counter()

        print("Video source opened successfully.")

    def read(self):

        success, frame = self.capture.read()

        if not success:
            return None, None, None

        self.frame_id += 1

        # Timestamp of the extracted video frame
        timestamp = (
            self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        )

        return frame, self.frame_id, timestamp

    def release(self):

        self.capture.release()
        cv2.destroyAllWindows()

        print("Video source released.")


def main():

    if len(sys.argv) < 2:
        print(
            "Usage: python input/camera_input.py "
            "<video_path_or_camera_index>"
        )
        return

    source_arg = sys.argv[1]

    # Convert numeric input into a webcam index
    if source_arg.isdigit():
        source = int(source_arg)
    else:
        source = str(Path(source_arg))

    video = VideoInput(source)

    try:

        while True:

            frame, frame_id, timestamp = video.read()

            if frame is None:
                break

            print(
                f"Frame: {frame_id} | "
                f"Timestamp: {timestamp:.2f}s"
            )

            cv2.imshow("PathSense - Video Input", frame)

            # Press Q to stop playback
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        video.release()


if __name__ == "__main__":
    main()
