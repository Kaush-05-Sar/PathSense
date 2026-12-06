
class WarningGenerator:

    def __init__(self):
        print("Warning generator initialized.")

    def generate(self, obj):

        label = obj["label"]

        # Get position information from SpatialAnalyzer.
        horizontal = obj.get("horizontal_position", "unknown")
        vertical = obj.get("vertical_position", "unknown")

        # Construct a natural position description.
        if horizontal == "unknown":
            position = vertical
        elif vertical == "unknown":
            position = horizontal
        else:
            position = f"{vertical} {horizontal}"

        priority = obj["priority"]

        # Get movement information from MotionAnalyzer.
        motion = obj.get("motion_status", "unknown")
        direction = obj.get("direction", "unknown")

        # Describe object movement.
        if motion == "moving":

            if direction == "uncertain":
                movement_description = "moving, direction uncertain"

            elif direction != "unknown":
                movement_description = f"moving {direction}"

            else:
                movement_description = "moving"

        elif motion == "stationary":

            movement_description = "stationary"

        else:

            movement_description = "movement unknown"

        # Generate warning according to priority.
        if priority == "high":

            return (
                f"High priority alert. "
                f"{label} detected near the {position}, "
                f"{movement_description}."
            )

        elif priority == "medium":

            return (
                f"Notice. {label} detected near the {position}, "
                f"{movement_description}."
            )

        return None
