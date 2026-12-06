
from ultralytics import YOLO
from pathlib import Path
import cv2


class StairDetector:

    def __init__(
        self,
        model_path="runs/detect/runs/stair/yolov8n_stairs/weights/best.pt",
        confidence_threshold=0.40,
        device="cpu"
    ):

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Stair model not found: {self.model_path.resolve()}"
            )

        self.model = YOLO(str(self.model_path))

        print("Stair detector initialized.")
        print("Device:", self.device)
        print("Classes:", self.model.names)

    def detect(self, frame):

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

                detections.append({
                    "label": label,
                    "confidence": round(confidence, 3),
                    "bbox": [x1, y1, x2, y2]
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
