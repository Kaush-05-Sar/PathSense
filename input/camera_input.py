
import cv2
import time
import sys
import threading
from pathlib import Path


class VideoInput:

    def __init__(self, source):

        self.is_webcam = isinstance(source, int)

        # Open video file or webcam
        self.capture = cv2.VideoCapture(source)

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Could not open video source: {source}"
            )

        if self.is_webcam:
            # Minimize OpenCV internal buffering to avoid stale frames.
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.frame_id = 0
        self.start_time = time.perf_counter()

        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._running = False
        self._latest_frame = None
        self._latest_frame_id = 0
        self._latest_timestamp = 0.0
        self._stream_ended = False
        self._capture_thread = None

        if self.is_webcam:
            self._running = True
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                daemon=True
            )
            self._capture_thread.start()

        print("Video source opened successfully.")

    def _capture_loop(self):

        while self._running:
            success, frame = self.capture.read()

            if not success:
                with self._lock:
                    self._stream_ended = True
                self._frame_event.set()
                break

            now = time.perf_counter() - self.start_time

            with self._lock:
                self.frame_id += 1
                self._latest_frame = frame
                self._latest_frame_id = self.frame_id
                self._latest_timestamp = now

            self._frame_event.set()

    def read(self):

        if self.is_webcam:
            if not self._frame_event.wait(timeout=1.0):
                return None, None, None

            with self._lock:
                if self._stream_ended or self._latest_frame is None:
                    return None, None, None

                frame = self._latest_frame.copy()
                frame_id = self._latest_frame_id
                timestamp = self._latest_timestamp
                self._frame_event.clear()

            return frame, frame_id, timestamp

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

        self._running = False
        self._frame_event.set()

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)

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
