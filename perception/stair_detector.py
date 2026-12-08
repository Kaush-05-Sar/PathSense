
from ultralytics import YOLO
from pathlib import Path
import cv2

from perception.depth_estimator import DepthEstimator


class StairDetector:

    def __init__(
        self,
        model_path="runs/detect/runs/stair/yolov8n_stairs/weights/best.pt",
        confidence_threshold=0.40,
        device="cpu",
        depth_estimator=None
    ):

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.depth_estimator = depth_estimator or DepthEstimator()

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Stair model not found: {self.model_path.resolve()}"
            )

        self.model = YOLO(str(self.model_path))

        print("Stair detector initialized.")
        print("Device:", self.device)
        print("Classes:", self.model.names)

    def detect(self, frame, original_shape=None):

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            imgsz=320,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                label = self.model.names[class_id]
                frame_height, frame_width = frame.shape[:2]
                center_x = (x1 + x2) / 2.0
                norm_x = center_x / max(frame_width, 1)
                if norm_x < 1.0 / 3.0:
                    horizontal_pos = "left"
                elif norm_x < 2.0 / 3.0:
                    horizontal_pos = "centre"
                else:
                    horizontal_pos = "right"

                distance_ft = self.depth_estimator.estimate_bbox_distance_ft(
                    [x1, y1, x2, y2],
                    frame.shape,
                    label=label,
                    original_shape=original_shape
                )
                distance_text = self.depth_estimator.format_distance_feet(distance_ft)

                detections.append({
                    "label": label,
                    "confidence": round(confidence, 3),
                    "bbox": [x1, y1, x2, y2],
                    "horizontal_position": horizontal_pos,
                    "distance_ft": distance_ft,
                    "distance_m": (
                        round(distance_ft / DepthEstimator.FEET_PER_METER, 2)
                        if distance_ft is not None
                        else None
                    ),
                    "distance_text": distance_text
                })

        return detections

    def draw_detections(self, frame, detections):

        output = frame.copy()

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            label = detection["label"]
            confidence = detection["confidence"]

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 165, 255),
                2
            )

            text = f"{label}: {confidence:.2f}"

            cv2.putText(
                output,
                text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2
            )

        return output
