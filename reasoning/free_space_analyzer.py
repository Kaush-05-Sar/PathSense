
import cv2
import numpy as np

from collections import deque


class FreeSpaceAnalyzer:

    def __init__(
        self,
        obstacle_margin=8,
        history_size=5,
        max_missing_frames=3
    ):

        self.obstacle_margin = obstacle_margin

        self.corridor_history = deque(
            maxlen=history_size
        )

        self.missing_corridor_frames = 0
        self.max_missing_frames = max_missing_frames

        print("Free space analyzer initialized.")

    # --------------------------------------------------
    # REMOVE TRACKED OBJECTS FROM WALKABLE MASK
    # --------------------------------------------------

    def remove_obstacles(
        self,
        walkable_mask,
        tracked_objects
    ):

        free_space_mask = walkable_mask.copy()

        height, width = free_space_mask.shape

        for obj in tracked_objects:

            bbox = obj.get("bbox")

            if bbox is None:
                continue

            x1, y1, x2, y2 = map(int, bbox)

            margin = self.obstacle_margin

            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)

            x2 = min(width, x2 + margin)
            y2 = min(height, y2 + margin)

            if x2 <= x1 or y2 <= y1:
                continue

            # Mark the object region as unavailable.
            free_space_mask[y1:y2, x1:x2] = 0

        return free_space_mask

    # --------------------------------------------------
    # DETECT FREE-SPACE CORRIDOR
    # --------------------------------------------------

    def detect_corridor(self, free_space_mask):

        height, width = free_space_mask.shape

        start_row = int(height * 0.65)

        region = free_space_mask[start_row:, :]

        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                region,
                connectivity=8
            )
        )

        if num_labels <= 1:
            return None

        bottom_band_start = int(
            region.shape[0] * 0.90
        )

        bottom_band = labels[bottom_band_start:, :]

        component_scores = []

        for component_id in range(1, num_labels):

            pixel_count = np.count_nonzero(
                bottom_band == component_id
            )

            if pixel_count > 0:

                component_scores.append(
                    (component_id, pixel_count)
                )

        if not component_scores:
            return None

        selected_component = max(
            component_scores,
            key=lambda item: item[1]
        )[0]

        component_mask = (
            labels == selected_component
        )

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

    # --------------------------------------------------
    # TEMPORAL CORRIDOR SMOOTHING
    # --------------------------------------------------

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

        self.corridor_history.append(corridor.copy())

        left = int(np.mean([
            item["left"]
            for item in self.corridor_history
        ]))

        right = int(np.mean([
            item["right"]
            for item in self.corridor_history
        ]))

        center = int(np.mean([
            item["center"]
            for item in self.corridor_history
        ]))

        return {
            "left": left,
            "right": right,
            "center": center
        }

    # --------------------------------------------------
    # ESTIMATE IMAGE-RELATIVE DIRECTION
    # --------------------------------------------------

    def estimate_direction(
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

        if offset > threshold:
            return "right"

        return "straight"

    # --------------------------------------------------
    # MAIN ANALYSIS FUNCTION
    # --------------------------------------------------

    def analyze(
        self,
        walkable_mask,
        tracked_objects
    ):

        # Remove tracked objects from walkable regions.
        free_space_mask = self.remove_obstacles(
            walkable_mask,
            tracked_objects
        )

        # Estimate remaining free-space corridor.
        corridor = self.detect_corridor(
            free_space_mask
        )

        # Smooth corridor across consecutive frames.
        corridor = self.smooth_corridor(
            corridor
        )

        # Estimate image-relative direction.
        direction = self.estimate_direction(
            corridor,
            free_space_mask.shape[1]
        )

        free_space_ratio = float(
            np.mean(free_space_mask)
        )

        return {

            "free_space_mask": free_space_mask,

            "free_space_ratio": free_space_ratio,

            "corridor": corridor,

            "direction": direction

        }
