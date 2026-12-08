
import cv2
import torch
import numpy as np

from collections import deque

from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation
)


class PathSegmenter:

    def __init__(
        self,
        model_name="nvidia/segformer-b0-finetuned-ade-512-512",
        device="cpu",
        input_size=256
    ):

        self.device = torch.device(device)
        self.input_size = input_size

        print("Loading PathSense PathSegmenter...")

        # -----------------------------------------
        # LOAD SEGFORMER MODEL
        # -----------------------------------------

        try:
            self.processor = SegformerImageProcessor.from_pretrained(
                model_name, local_files_only=True
            )
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name, local_files_only=True
            )
        except Exception:
            self.processor = SegformerImageProcessor.from_pretrained(
                model_name
            )
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name
            )

        self.model.to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label

        # -----------------------------------------
        # WALKABLE CLASS DEFINITIONS
        # -----------------------------------------

        self.walkable_classes = {
            "road",
            "sidewalk",
            "path",
            "floor"
        }

        self.walkable_class_ids = {
            int(class_id)
            for class_id, label in self.id2label.items()
            if label.lower() in self.walkable_classes
        }

        # -----------------------------------------
        # WALL & STRUCTURAL BARRIER DEFINITIONS
        # -----------------------------------------

        self.wall_classes = {
            "wall",
            "building",
            "fence",
            "railing",
            "column"
        }

        self.wall_class_ids = {
            int(class_id)
            for class_id, label in self.id2label.items()
            if label.lower() in self.wall_classes
        }

        print("PathSegmenter initialized.")
        print("Device:", self.device)
        print("Walkable class IDs:", self.walkable_class_ids)
        print("Wall/barrier class IDs:", self.wall_class_ids)

        # -----------------------------------------
        # TEMPORAL SMOOTHING
        # -----------------------------------------

        self.corridor_history = deque(maxlen=5)

        self.missing_corridor_frames = 0
        self.max_missing_frames = 3

    # =============================================
    # CONNECTED COMPONENT CORRIDOR DETECTION
    # =============================================

    def detect_corridor(self, walkable_mask):

        height, width = walkable_mask.shape

        start_row = int(height * 0.65)

        region = walkable_mask[start_row:, :]

        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                region,
                connectivity=8
            )
        )

        if num_labels <= 1:
            return None

        # Examine the bottom 10% of the region.
        bottom_band_start = int(region.shape[0] * 0.90)

        bottom_band = labels[bottom_band_start:, :]

        component_scores = []

        for component_id in range(1, num_labels):

            touches_bottom = np.any(
                bottom_band == component_id
            )

            if touches_bottom:

                pixel_count = np.count_nonzero(
                    bottom_band == component_id
                )

                component_scores.append(
                    (component_id, pixel_count)
                )

        if not component_scores:
            return None

        # Select the component with the largest
        # connection to the bottom of the frame.
        selected_component = max(
            component_scores,
            key=lambda item: item[1]
        )[0]

        component_mask = (
            labels == selected_component
        )

        # Examine the lowest 20% of the region.
        near_region_start = int(
            region.shape[0] * 0.80
        )

        near_component = component_mask[
            near_region_start:, :
        ]

        rows, columns = np.where(near_component)

        if len(columns) == 0:
            return None

        left = int(columns.min())
        right = int(columns.max())

        return {
            "left": left,
            "right": right,
            "center": int((left + right) / 2)
        }

    # =============================================
    # TEMPORAL CORRIDOR SMOOTHING
    # =============================================

    def smooth_corridor(self, corridor):

        if corridor is None:

            self.missing_corridor_frames += 1

            if (
                self.missing_corridor_frames
                >= self.max_missing_frames
            ):
                self.corridor_history.clear()

            return None

        self.missing_corridor_frames = 0

        self.corridor_history.append({
            "left": corridor["left"],
            "right": corridor["right"],
            "center": corridor["center"]
        })

        smoothed_left = int(
            np.mean([
                item["left"]
                for item in self.corridor_history
            ])
        )

        smoothed_right = int(
            np.mean([
                item["right"]
                for item in self.corridor_history
            ])
        )

        smoothed_center = int(
            np.mean([
                item["center"]
                for item in self.corridor_history
            ])
        )

        return {
            "left": smoothed_left,
            "right": smoothed_right,
            "center": smoothed_center
        }

    # =============================================
    # PATH DIRECTION ESTIMATION
    # =============================================

    def estimate_path_direction(
        self,
        corridor,
        image_width
    ):

        if corridor is None:
            return "unknown"

        image_center = image_width / 2

        offset = corridor["center"] - image_center

        threshold = image_width * 0.10

        if offset < -threshold:
            return "left"

        elif offset > threshold:
            return "right"

        return "straight"

    # =============================================
    # MAIN SEGMENTATION FUNCTION
    # =============================================

    @torch.inference_mode()
    def segment(self, frame_rgb):

        original_height, original_width = frame_rgb.shape[:2]

        # -----------------------------------------
        # IMAGE PREPROCESSING
        # -----------------------------------------

        processor_kwargs = {"images": frame_rgb, "return_tensors": "pt"}
        if self.input_size is not None:
            processor_kwargs["size"] = {
                "height": self.input_size,
                "width": self.input_size
            }

        inputs = self.processor(**processor_kwargs)

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # -----------------------------------------
        # SEMANTIC SEGMENTATION
        # -----------------------------------------

        outputs = self.model(**inputs)

        logits = torch.nn.functional.interpolate(
            outputs.logits,
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False
        )

        segmentation_mask = logits.argmax(dim=1)[0]

        segmentation_mask = (
            segmentation_mask.cpu().numpy()
        )

        # -----------------------------------------
        # WALKABLE AREA EXTRACTION
        # -----------------------------------------

        walkable_mask = np.isin(
            segmentation_mask,
            list(self.walkable_class_ids)
        ).astype(np.uint8)

        wall_mask = np.isin(
            segmentation_mask,
            list(self.wall_class_ids)
        ).astype(np.uint8)

        walkable_area_ratio = float(
            np.mean(walkable_mask)
        )

        # -----------------------------------------
        # WALKABLE REGION BOUNDARIES
        # -----------------------------------------

        row_positions = np.where(
            np.any(walkable_mask > 0, axis=1)
        )[0]

        if len(row_positions) > 0:

            top_boundary = int(row_positions[0])
            bottom_boundary = int(row_positions[-1])

        else:

            top_boundary = None
            bottom_boundary = None

        # -----------------------------------------
        # CORRIDOR DETECTION
        # -----------------------------------------

        corridor = self.detect_corridor(
            walkable_mask
        )

        # -----------------------------------------
        # TEMPORAL SMOOTHING
        # -----------------------------------------

        corridor = self.smooth_corridor(
            corridor
        )

        # -----------------------------------------
        # PATH DIRECTION
        # -----------------------------------------

        path_direction = self.estimate_path_direction(
            corridor,
            original_width
        )

        # -----------------------------------------
        # RETURN RESULTS
        # -----------------------------------------

        return {

            "segmentation_mask": segmentation_mask,

            "walkable_mask": walkable_mask,

            "wall_mask": wall_mask,

            "walkable_area_ratio": walkable_area_ratio,

            "walkable_boundaries": {
                "top": top_boundary,
                "bottom": bottom_boundary
            },

            "corridor": corridor,

            "path_direction": path_direction

        }
