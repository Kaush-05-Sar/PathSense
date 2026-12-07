
class WarningGenerator:

    def __init__(self):
        print("Warning generator initialized.")

    @staticmethod
    def classify_distance(obj):
        relative_size = obj.get("relative_size", 0.0)
        vertical = obj.get("vertical_position", "unknown")

        if relative_size >= 0.08 or (relative_size >= 0.05 and vertical == "lower"):
            return "very near"
        if relative_size >= 0.025 or vertical == "lower":
            return "near"
        if relative_size >= 0.008:
            return "ahead"
        return "far"

    @staticmethod
    def describe_side(obj, distance):
        horizontal = obj.get("horizontal_position", "unknown")
        vertical = obj.get("vertical_position", "unknown")
        relative_size = obj.get("relative_size", 0.0)

        is_beside = (
            horizontal in ("left", "right")
            and distance in ("very near", "near")
            and (vertical == "lower" or relative_size >= 0.04)
        )

        if is_beside:
            return f"beside you on the {horizontal}"
        if horizontal == "left":
            return "on your left"
        if horizontal == "right":
            return "on your right"
        if horizontal == "centre":
            return "in front"
        return ""

    @staticmethod
    def describe_motion(obj):
        motion = obj.get("motion_status", "unknown")
        direction = obj.get("direction", "unknown")

        if motion == "moving":
            if direction == "approaching":
                return "approaching"
            if direction == "moving_away":
                return "moving away"
            if direction == "lateral":
                dx = obj.get("horizontal_motion", 0.0)
                if dx > 0:
                    return "moving right"
                if dx < 0:
                    return "moving left"
                return "moving across"
            if direction == "uncertain":
                return "moving"
            if direction != "unknown":
                return f"moving {direction}"
            return "moving"

        if motion == "stationary":
            return "stationary"

        return ""

    def generate(self, obj, allow_low=False):

        priority = obj.get("priority", "low")
        if priority == "low" and not allow_low:
            return None

        label = obj["label"]
        distance = obj.get("distance_label") or self.classify_distance(obj)
        side = self.describe_side(obj, distance)
        movement = self.describe_motion(obj)

        parts = [label, distance]
        if side:
            parts.append(side)
        if movement:
            parts.append(movement)

        prefix = "Alert. " if priority == "high" else ""
        return f"{prefix}{', '.join(parts)}."
