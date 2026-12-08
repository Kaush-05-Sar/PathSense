from pathlib import Path

import numpy as np
from ultralytics import YOLO

from perception.depth_estimator import DepthEstimator


class SurfaceHazardDetector:
    """
    Detects potholes and road damage (cracks) using the locally trained
    PathSense YOLOv8 model, enriched with spatial position, walkable-path
    overlap, and estimated distance in feet.

    Class mapping:
        0 -> pothole
        1 -> crack
    """

    CLASS_NAMES = {
        0: "pothole",
        1: "crack",
    }

    DEFAULT_V3_PATH = Path(
        "runs/detect/surface_hazards/yolov8n_pothole_crack_v3/weights/best.pt"
    )
    DEFAULT_V2_PATH = Path(
        "runs/detect/surface_hazards/yolov8n_pothole_crack_v2/weights/best.pt"
    )
    DEFAULT_V1_PATH = Path(
        "runs/detect/surface_hazards/yolov8n_pothole_crack/weights/best.pt"
    )

    def __init__(
        self,
        model_path=None,
        confidence_threshold=0.28,
        iou_threshold=0.45,
        image_size=640,
        device="cpu",
        depth_estimator=None,
        min_box_area_ratio=0.0003,
        max_top_y_ratio=0.18,
    ):
        if model_path is None:
            if self.DEFAULT_V3_PATH.exists():
                resolved = self.DEFAULT_V3_PATH
            elif self.DEFAULT_V2_PATH.exists():
                resolved = self.DEFAULT_V2_PATH
            else:
                resolved = self.DEFAULT_V1_PATH
        else:
            resolved = Path(model_path)
            if not resolved.exists() and self.DEFAULT_V1_PATH.exists():
                resolved = self.DEFAULT_V1_PATH

        self.model_path = resolved
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.image_size = int(image_size)
        self.device = device
        self.depth_estimator = depth_estimator or DepthEstimator()
        self.min_box_area_ratio = float(min_box_area_ratio)
        self.max_top_y_ratio = float(max_top_y_ratio)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Surface hazard model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        print("Surface hazard detector initialized.")
        print("Model:", self.model_path)
        print("Device:", self.device)
        print("Image size:", self.image_size)
        print("Classes:", self.CLASS_NAMES)
        print("Confidence threshold:", self.confidence_threshold)

    @staticmethod
    def _horizontal_position(center_x, width):
        norm_x = center_x / max(width, 1)
        if norm_x < 1.0 / 3.0:
            return "left"
        if norm_x < 2.0 / 3.0:
            return "centre"
        return "right"

    @staticmethod
    def _box_walkable_overlap(bbox, walkable_mask):
        if walkable_mask is None:
            return None
        height, width = walkable_mask.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return float(np.mean(walkable_mask[y1:y2, x1:x2] > 0))

    @staticmethod
    def _corridor_relation(bbox, corridor, near_margin=40):
        if corridor is None:
            return "unknown"
        x1, _, x2, _ = bbox
        left = corridor["left"]
        right = corridor["right"]
        if x2 >= left and x1 <= right:
            return "blocking"
        dist = (left - x2) if x2 < left else (x1 - right)
        if dist <= near_margin:
            return "near_path"
        return "outside_path"

    def detect(self, frame, walkable_mask=None, corridor=None, original_shape=None):
        frame_height, frame_width = frame.shape[:2]
        frame_area = max(1, frame_height * frame_width)

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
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
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1 = max(0, min(frame_width - 1, x1))
                x2 = max(0, min(frame_width, x2))
                y1 = max(0, min(frame_height - 1, y1))
                y2 = max(0, min(frame_height, y2))

                box_area = max(0, x2 - x1) * max(0, y2 - y1)
                if box_area / frame_area < self.min_box_area_ratio:
                    continue

                # Suppress sky/upper-wall false positives on road damage.
                if y2 < int(self.max_top_y_ratio * frame_height):
                    continue

                label = self.CLASS_NAMES[class_id]
                center_x = (x1 + x2) / 2.0
                horizontal_pos = self._horizontal_position(center_x, frame_width)

                walk_overlap = self._box_walkable_overlap(
                    [x1, y1, x2, y2], walkable_mask
                )
                # Filter detections far off the road/walkable surface when
                # walkable surface is clearly visible in the frame.
                if (
                    walk_overlap is not None
                    and walkable_mask is not None
                    and float(np.mean(walkable_mask > 0)) >= 0.10
                    and walk_overlap < 0.05
                    and confidence < 0.55
                ):
                    continue

                distance_ft = self.depth_estimator.estimate_bbox_distance_ft(
                    [x1, y1, x2, y2],
                    frame.shape,
                    label=label,
                    original_shape=original_shape,
                )
                distance_text = self.depth_estimator.format_distance_feet(distance_ft)

                detections.append(
                    {
                        "label": label,
                        "class_id": class_id,
                        "confidence": round(confidence, 3),
                        "bbox": [x1, y1, x2, y2],
                        "horizontal_position": horizontal_pos,
                        "relative_size": round(box_area / frame_area, 4),
                        "path_relation": self._corridor_relation(
                            [x1, y1, x2, y2], corridor
                        ),
                        "distance_ft": distance_ft,
                        "distance_m": (
                            round(distance_ft / DepthEstimator.FEET_PER_METER, 2)
                            if distance_ft is not None
                            else None
                        ),
                        "distance_text": distance_text,
                    }
                )

        # Nearest / most central road damage first.
        detections.sort(
            key=lambda d: (
                0 if d["path_relation"] == "blocking" else 1,
                d["distance_ft"] if d["distance_ft"] is not None else 999.0,
                -d["confidence"],
            )
        )
        return detections
