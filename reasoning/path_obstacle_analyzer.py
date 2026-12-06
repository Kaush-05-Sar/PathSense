
class PathObstacleAnalyzer:

    def __init__(
        self,
        near_path_margin=40
    ):

        self.near_path_margin = near_path_margin

        print("Path obstacle analyzer initialized.")

    # --------------------------------------------------
    # CHECK HORIZONTAL OVERLAP
    # --------------------------------------------------

    def calculate_horizontal_overlap(
        self,
        bbox,
        corridor
    ):

        x1, y1, x2, y2 = bbox

        corridor_left = corridor["left"]
        corridor_right = corridor["right"]

        overlap_left = max(
            x1,
            corridor_left
        )

        overlap_right = min(
            x2,
            corridor_right
        )

        overlap_width = max(
            0,
            overlap_right - overlap_left
        )

        object_width = max(
            1,
            x2 - x1
        )

        overlap_ratio = (
            overlap_width / object_width
        )

        return overlap_ratio

    # --------------------------------------------------
    # CLASSIFY OBJECT RELATIVE TO CORRIDOR
    # --------------------------------------------------

    def classify_object(
        self,
        obj,
        corridor
    ):

        bbox = obj.get("bbox")

        if bbox is None:
            return "unknown"

        if corridor is None:
            return "unknown"

        x1, y1, x2, y2 = bbox

        corridor_left = corridor["left"]
        corridor_right = corridor["right"]

        # Check overlap.
        if (
            x2 >= corridor_left
            and x1 <= corridor_right
        ):

            return "blocking"

        # Check distance from corridor.
        if x2 < corridor_left:

            distance = corridor_left - x2

        else:

            distance = x1 - corridor_right

        if distance <= self.near_path_margin:

            return "near_path"

        return "outside_path"

    # --------------------------------------------------
    # ANALYZE ALL OBJECTS
    # --------------------------------------------------

    def analyze(
        self,
        tracked_objects,
        corridor
    ):

        results = []

        for obj in tracked_objects:

            object_data = obj.copy()

            classification = self.classify_object(
                object_data,
                corridor
            )

            overlap_ratio = 0.0

            if corridor is not None:

                overlap_ratio = (
                    self.calculate_horizontal_overlap(
                        object_data["bbox"],
                        corridor
                    )
                )

            object_data["path_relation"] = classification

            object_data["corridor_overlap"] = overlap_ratio

            results.append(object_data)

        return results
