
import cv2
from ultralytics import YOLO


class ObjectDetector:

    def __init__(
        self,
        model_path="yolov8n.pt",
        confidence_threshold=0.35,
        image_size=640
    ):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size

        print("YOLOv8 object detector loaded successfully.")

    def detect(self, frame_rgb):

        # Ultralytics expects OpenCV-style BGR NumPy images.
        frame_bgr = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        results = self.model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device="cpu",
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                label = self.model.names[class_id]

                detections.append({
                    "class_id": class_id,
                    "label": label,
                    "confidence": confidence,
                    "bbox": [
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ]
                })

        return detections

    def draw_detections(self, frame_rgb, detections):

        # Convert RGB to BGR for OpenCV display.
        display_frame = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]
            label = detection["label"]
            confidence = detection["confidence"]

            # Draw bounding box.
            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display class and confidence.
            text = f"{label}: {confidence:.2f}"

            cv2.putText(
                display_frame,
                text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return display_frame
