
import math


class MotionAnalyzer:

    def __init__(
        self,
        movement_threshold=8.0,
        history_size=5
    ):

        self.movement_threshold = movement_threshold
        self.history_size = history_size

        self.previous_objects = {}

        print("Motion analyzer initialized.")

    # --------------------------------------------------
    # CALCULATE BOUNDING BOX CENTER
    # --------------------------------------------------

    def get_center(self, bbox):

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        return center_x, center_y

    # --------------------------------------------------
    # CALCULATE MOVEMENT DISTANCE
    # --------------------------------------------------

    def calculate_displacement(
        self,
        previous_center,
        current_center
    ):

        dx = current_center[0] - previous_center[0]
        dy = current_center[1] - previous_center[1]

        distance = math.sqrt(
            dx ** 2 + dy ** 2
        )

        return dx, dy, distance

    # --------------------------------------------------
    # CLASSIFY APPARENT MOVEMENT
    # --------------------------------------------------

    def classify_movement(
        self,
        previous_center,
        current_center,
        displacement
    ):

        if displacement < self.movement_threshold:

            return "stationary"

        previous_y = previous_center[1]
        current_y = current_center[1]

        vertical_change = current_y - previous_y

        if vertical_change > self.movement_threshold:

            return "approaching"

        elif vertical_change < -self.movement_threshold:

            return "moving_away"

        return "lateral"

    # --------------------------------------------------
    # ANALYZE OBJECT MOTION
    # --------------------------------------------------

    def analyze(
        self,
        objects,
        timestamp
    ):

        analyzed_objects = []

        current_objects = {}

        for obj in objects:

            object_data = obj.copy()

            track_id = object_data.get("track_id")

            bbox = object_data.get("bbox")

            if track_id is None or bbox is None:

                object_data["motion"] = "unknown"
                object_data["motion_status"] = "unknown"
                object_data["direction"] = "unknown"
                object_data["motion_direction"] = "unknown"
                object_data["displacement"] = 0.0
                object_data["speed"] = 0.0
                object_data["image_speed_px_s"] = 0.0

                analyzed_objects.append(object_data)

                continue

            center = self.get_center(bbox)

            previous = self.previous_objects.get(track_id)

            if previous is None:

                object_data["motion"] = "unknown"
                object_data["motion_status"] = "unknown"
                object_data["direction"] = "unknown"
                object_data["motion_direction"] = "unknown"
                object_data["displacement"] = 0.0
                object_data["speed"] = 0.0
                object_data["image_speed_px_s"] = 0.0

            else:

                previous_center = previous["center"]

                previous_timestamp = previous["timestamp"]

                dx, dy, displacement = (
                    self.calculate_displacement(
                        previous_center,
                        center
                    )
                )

                elapsed_time = (
                    timestamp - previous_timestamp
                )

                if elapsed_time > 0:

                    speed = displacement / elapsed_time

                else:

                    speed = 0.0

                movement = self.classify_movement(
                    previous_center,
                    center,
                    displacement
                )

                rounded_speed = round(speed, 2)
                if movement == "stationary":
                    motion_status = "stationary"
                    direction = "unknown"
                elif movement == "unknown":
                    motion_status = "unknown"
                    direction = "unknown"
                else:
                    motion_status = "moving"
                    direction = movement

                object_data["motion"] = movement
                object_data["motion_status"] = motion_status
                object_data["direction"] = direction
                object_data["motion_direction"] = movement

                object_data["displacement"] = round(
                    displacement,
                    2
                )

                object_data["speed"] = rounded_speed
                object_data["image_speed_px_s"] = rounded_speed

                object_data["horizontal_motion"] = dx

                object_data["vertical_motion"] = dy

            current_objects[track_id] = {
                "center": center,
                "timestamp": timestamp
            }

            analyzed_objects.append(object_data)

        self.previous_objects = current_objects

        return analyzed_objects
