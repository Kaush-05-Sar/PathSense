from pathlib import Path

from ultralytics import YOLO


class SurfaceHazardDetector:
    """
    Detects potholes and cracks using the locally trained PathSense model.

    Class mapping:
        0 -> pothole
        1 -> crack

    These detections are experimental visual cues. They do not establish
    physical distance, depth, or whether a hazard is directly in the user's path.
    """

    CLASS_NAMES = {
        0: "pothole",
        1: "crack"
    }

    def __init__(
        self,
        model_path=(
            "runs/detect/surface_hazards/"
            "yolov8n_pothole_crack/weights/best.pt"
        ),
        confidence_threshold=0.35,
        device="cpu"
    ):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Surface hazard model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        print("Surface hazard detector initialized.")
        print("Model:", self.model_path)
        print("Device:", self.device)
        print("Classes:", self.CLASS_NAMES)
        print("Confidence threshold:", self.confidence_threshold)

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

                # Ignore any unexpected class IDs.
                if class_id not in self.CLASS_NAMES:
                    continue

                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detections.append({
                    "label": self.CLASS_NAMES[class_id],
                    "class_id": class_id,
                    "confidence": round(confidence, 3),
                    "bbox": [x1, y1, x2, y2]
                })

        return detections
