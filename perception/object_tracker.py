
from pathlib import Path

import cv2
from ultralytics import YOLO


class ObjectTracker:

    def __init__(
        self,
        model_path="yolov8n.pt",
        confidence_threshold=0.35,
        image_size=640
    ):

        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size

        # Keep the general COCO model and load the custom street-scene model
        # alongside it once training has produced its checkpoint.
        scene_model_path = (
            Path(__file__).resolve().parents[1]
            / "runs"
            / "detect"
            / "scene_objects"
            / "yolov8n_scene_objects"
            / "weights"
            / "best.pt"
        )
        self.scene_model = YOLO(str(scene_model_path)) if scene_model_path.is_file() else None

        # Navigation-relevant COCO classes.
        self.allowed_classes = {
            "person",
            "dog",
            "cat",
            "bicycle",
            "car",
            "motorcycle",
            "bus",
            "truck",
            "bench",
            "chair",
            "suitcase",
            "backpack",
            "handbag",
            "traffic light",
            "stop sign",
            "fire hydrant",
            "potted plant",
            "parking meter"
        }

        # Convert class names into YOLO class IDs.
        self.allowed_class_ids = [
            class_id
            for class_id, name in self.model.names.items()
            if name in self.allowed_classes
        ]

        print("Focused navigation object tracker initialized.")
        print("Enabled classes:", [
            self.model.names[class_id]
            for class_id in self.allowed_class_ids
        ])

    def track(self, frame_rgb):

        frame_bgr = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        results = self.model.track(
            source=frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device="cpu",
            classes=self.allowed_class_ids,
            verbose=False
        )

        tracked_objects = []

        for result in results:

            if result.boxes is None:
                continue

            boxes = result.boxes

            if boxes.id is None:
                continue

            for box in boxes:

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                track_id = int(box.id[0].item())

                label = self.model.names[class_id]

                tracked_objects.append({
                    "track_id": track_id,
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

        if self.scene_model is not None:
            scene_results = self.scene_model.track(
                source=frame_bgr,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.confidence_threshold,
                imgsz=self.image_size,
                device="cpu",
                verbose=False,
            )
            for result in scene_results:
                if result.boxes is None or result.boxes.id is None:
                    continue
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    class_id = int(box.cls[0].item())
                    tracked_objects.append({
                        "track_id": 1000000 + int(box.id[0].item()),
                        "class_id": len(self.model.names) + class_id,
                        "label": self.scene_model.names[class_id],
                        "confidence": float(box.conf[0].item()),
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    })

        return tracked_objects

    def draw_tracks(self, frame_rgb, tracked_objects):

        display_frame = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        for obj in tracked_objects:

            x1, y1, x2, y2 = obj["bbox"]

            label = obj["label"]
            confidence = obj["confidence"]
            track_id = obj["track_id"]

            display_text = (
                f"{label} ID:{track_id} "
                f"{confidence:.2f}"
            )

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                display_text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return display_frame
