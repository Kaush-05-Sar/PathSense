from perception.depth_estimator import DepthEstimator


class WarningGenerator:

    def __init__(self):
        print("Warning generator initialized.")

    @staticmethod
    def classify_distance(obj):
        distance_ft = obj.get("distance_ft")
        if distance_ft is not None:
            if distance_ft <= 4.5:
                return "very near"
            if distance_ft <= 9.0:
                return "near"
            if distance_ft <= 18.0:
                return "ahead"
            return "far"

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
        distance_ft = obj.get("distance_ft")

        near_enough = (
            (distance_ft is not None and distance_ft <= 6.0)
            or (distance in ("very near", "near") and (vertical == "lower" or relative_size >= 0.04))
        )

        is_beside = horizontal in ("left", "right") and near_enough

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

    @staticmethod
    def _distance_phrase(obj, fallback_label):
        distance_text = obj.get("distance_text")
        if distance_text:
            return distance_text
        distance_ft = obj.get("distance_ft")
        if distance_ft is not None:
            return DepthEstimator.format_distance_feet(distance_ft)
        return fallback_label

    def generate(self, obj, allow_low=False):

        priority = obj.get("priority", "low")
        if priority == "low" and not allow_low:
            return None

        label = obj["label"]
        distance_label = obj.get("distance_label") or self.classify_distance(obj)
        distance_phrase = self._distance_phrase(obj, distance_label)
        side = self.describe_side(obj, distance_label)
        movement = self.describe_motion(obj)

        parts = [label, distance_phrase]
        if side:
            parts.append(side)
        if movement:
            parts.append(movement)

        prefix = "Alert. " if priority == "high" else ""
        return f"{prefix}{', '.join(parts)}."

    def generate_surface_warning(self, hazard):
        label = hazard.get("label", "road damage")
        spoken_label = "road crack" if label == "crack" else label.replace("_", " ")
        distance_phrase = self._distance_phrase(hazard, "ahead")
        side = self.describe_side(hazard, self.classify_distance(hazard))

        parts = [spoken_label, distance_phrase]
        if side:
            parts.append(side)
        return f"Caution. {', '.join(parts)}."

    def generate_stair_warning(self, stair):
        label = stair.get("label", "stairs")
        if label == "upstair":
            spoken_label = "Ascending stairs"
            prefix = "Caution."
        elif label == "downstair":
            spoken_label = "Descending stairs"
            prefix = "Warning."
        else:
            spoken_label = "Stairs"
            prefix = "Caution."

        distance_phrase = self._distance_phrase(stair, "ahead")
        side = self.describe_side(stair, self.classify_distance(stair))

        parts = [spoken_label, distance_phrase]
        if side:
            parts.append(side)
        return f"{prefix} {', '.join(parts)}."

    def generate_structure_warning(self, item):
        label = item.get("label", "")
        distance_phrase = self._distance_phrase(item, "ahead")
        side = self.describe_side(item, self.classify_distance(item))

        if label == "wall":
            prefix = "Warning." if item.get("is_blocking") else "Caution."
            parts = ["Wall", distance_phrase]
            if side:
                parts.append(side)
            return f"{prefix} {', '.join(parts)}."

        if label == "left_turn":
            return f"Left turn ahead, {distance_phrase}."
        if label == "right_turn":
            return f"Right turn ahead, {distance_phrase}."
        if label == "turn_ahead":
            return f"Turn ahead, {distance_phrase}."
        if label == "dead_end":
            return f"Warning. Dead end ahead, {distance_phrase}."

        if label == "corner":
            corner_type = item.get("corner_type", "corner")
            if corner_type == "left_corner":
                spoken = "Corner opening left"
            elif corner_type == "right_corner":
                spoken = "Corner opening right"
            else:
                spoken = "Wall corner"
            parts = [spoken, distance_phrase]
            if side:
                parts.append(side)
            return f"Caution. {', '.join(parts)}."

        return None
