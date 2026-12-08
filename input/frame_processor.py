
import cv2


class FrameProcessor:

    def __init__(self, target_width=640, target_height=640, sample_interval=2):
        self.target_width = target_width
        self.target_height = target_height
        self.sample_interval = sample_interval

    def process(self, frame, frame_id, timestamp):

        # 1. Frame sampling
        if frame_id % self.sample_interval != 0:
            return None

        orig_shape = frame.shape[:2]

        # 2. Resize the frame
        resized_frame = cv2.resize(
            frame,
            (self.target_width, self.target_height)
        )

        # 3. Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            resized_frame,
            cv2.COLOR_BGR2RGB
        )

        # 4. Return processed frame and metadata
        return {
            "frame": rgb_frame,
            "frame_id": frame_id,
            "timestamp": timestamp,
            "original_shape": orig_shape
        }
