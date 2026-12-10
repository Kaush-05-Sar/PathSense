
from collections import defaultdict, deque
from statistics import median

from perception.depth_estimator import DepthEstimator


class SpatialAnalyzer:

    def __init__(self, depth_estimator=None):
        self.depth_estimator = depth_estimator or DepthEstimator()
        self._distance_history = defaultdict(lambda: deque(maxlen=5))
        print("Spatial analyzer initialized.")

    def get_horizontal_position(self, center_x, image_width):

        normalized_x = center_x / image_width

        if normalized_x < 1 / 3:
            return "left"

        elif normalized_x < 2 / 3:
            return "centre"

        return "right"

    def get_vertical_position(self, center_y, image_height):

        normalized_y = center_y / image_height

        if normalized_y < 1 / 3:
            return "upper"

        elif normalized_y < 2 / 3:
            return "middle"

        return "lower"

    def analyze(self, tracked_objects, frame_shape, original_shape=None):

        image_height, image_width = frame_shape[:2]

        spatial_objects = []

        for obj in tracked_objects:

            x1, y1, x2, y2 = obj["bbox"]

            # Calculate the bounding-box centre.
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # Determine image-relative position.
            horizontal_position = self.get_horizontal_position(
                center_x,
                image_width
            )

            vertical_position = self.get_vertical_position(
                center_y,
                image_height
            )

            # Calculate bounding-box area.
            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)

            box_area = box_width * box_height
            image_area = image_width * image_height

            relative_size = box_area / image_area

            # Estimate metric distance in feet.
            distance_ft = self.depth_estimator.estimate_bbox_distance_ft(
                obj["bbox"],
                frame_shape,
                label=obj.get("label"),
                original_shape=original_shape
            )
            track_id = obj.get("track_id")
            if distance_ft is not None and track_id is not None:
                history = self._distance_history[track_id]
                history.append(float(distance_ft))
                distance_ft = round(median(history), 1)
            distance_m = (
                round(distance_ft / DepthEstimator.FEET_PER_METER, 2)
                if distance_ft is not None
                else None
            )
            distance_text = (
                self.depth_estimator.format_distance_feet(distance_ft)
                if distance_ft is not None
                else ""
            )

            # Preserve original tracking information.
            spatial_info = obj.copy()

            spatial_info.update({
                "center": [
                    round(center_x, 2),
                    round(center_y, 2)
                ],
                "horizontal_position": horizontal_position,
                "vertical_position": vertical_position,
                "relative_size": round(relative_size, 4),
                "distance_ft": distance_ft,
                "distance_m": distance_m,
                "distance_text": distance_text
            })

            spatial_objects.append(spatial_info)

        active_ids = {obj.get("track_id") for obj in tracked_objects}
        for track_id in list(self._distance_history):
            if track_id not in active_ids:
                del self._distance_history[track_id]

        return spatial_objects
