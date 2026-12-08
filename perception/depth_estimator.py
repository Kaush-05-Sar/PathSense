import math


class DepthEstimator:
    """
    Estimates approximate physical distance in feet (and meters) between the
    user/camera and detected obstacles using ground-plane pinhole geometry and
    real-world object height priors.
    """

    FEET_PER_METER = 3.28084

    # Typical real-world heights (in feet) for navigation-relevant classes.
    OBJECT_HEIGHT_PRIORS_FT = {
        "person": 5.5,
        "bicycle": 3.6,
        "car": 4.9,
        "motorcycle": 3.8,
        "bus": 9.8,
        "truck": 8.5,
        "bench": 2.6,
        "chair": 2.8,
        "suitcase": 2.2,
        "backpack": 1.6,
        "handbag": 1.3,
        "traffic light": 2.8,
        "stop sign": 2.5,
        "fire hydrant": 2.6,
        "potted plant": 2.5,
        "parking meter": 4.0,
    }

    # Classes whose bounding box lies directly on the ground plane.
    GROUND_PLANE_CLASSES = {
        "pothole",
        "crack",
        "road_damage",
        "manhole",
        "speed_bump",
        "uneven_surface",
        "curb",
        "upstair",
        "downstair",
        "stairs",
        "wall",
        "corner",
        "left_turn",
        "right_turn",
        "dead_end",
    }

    def __init__(
        self,
        camera_height_ft=4.5,
        camera_pitch_deg=8.0,
        vertical_fov_deg=55.0,
        min_distance_ft=1.0,
        max_distance_ft=80.0,
    ):
        self.camera_height_ft = float(camera_height_ft)
        self.camera_pitch_deg = float(camera_pitch_deg)
        self.vertical_fov_deg = float(vertical_fov_deg)
        self.min_distance_ft = float(min_distance_ft)
        self.max_distance_ft = float(max_distance_ft)

    def _focal_length_px(self, frame_height):
        half_fov_rad = math.radians(self.vertical_fov_deg / 2.0)
        return (frame_height / 2.0) / max(math.tan(half_fov_rad), 1e-6)

    def _clamp_distance(self, distance_ft):
        return max(self.min_distance_ft, min(self.max_distance_ft, distance_ft))

    def estimate_ground_point_distance_ft(self, y_px, frame_height):
        """
        Project a ground-contact pixel row `y_px` onto the flat ground plane
        ahead of the camera and return distance in feet.
        """
        if frame_height <= 0:
            return None

        focal_y = self._focal_length_px(frame_height)
        principal_y = frame_height / 2.0

        # Positive angle means looking downward below the optical axis.
        ray_angle_rad = math.atan2(y_px - principal_y, focal_y)
        total_depression_rad = math.radians(self.camera_pitch_deg) + ray_angle_rad

        # Above the horizon (angle <= ~1.5 deg), ground-plane projection diverges.
        if total_depression_rad <= math.radians(1.5):
            return self.max_distance_ft

        distance_ft = self.camera_height_ft / math.tan(total_depression_rad)
        return self._clamp_distance(distance_ft)

    def estimate_height_prior_distance_ft(self, bbox, label, frame_height):
        """
        Estimate distance in feet from apparent bounding-box height and a
        typical physical height prior for known object classes.
        """
        prior_height_ft = self.OBJECT_HEIGHT_PRIORS_FT.get(label)
        if prior_height_ft is None or frame_height <= 0:
            return None

        _, y1, _, y2 = bbox
        box_height_px = max(1.0, float(y2 - y1))
        focal_y = self._focal_length_px(frame_height)

        distance_ft = (prior_height_ft * focal_y) / box_height_px
        return self._clamp_distance(distance_ft)

    def estimate_bbox_distance_ft(self, bbox, frame_shape, label=None):
        """
        Estimate distance in feet to an obstacle given its [x1, y1, x2, y2]
        bounding box and optional class label.
        """
        frame_height = frame_shape[0]
        x1, y1, x2, y2 = bbox

        ground_dist = self.estimate_ground_point_distance_ft(y2, frame_height)
        if ground_dist is None:
            return None

        label_key = (label or "").lower()

        if label_key in self.GROUND_PLANE_CLASSES:
            return round(ground_dist, 1)

        height_dist = self.estimate_height_prior_distance_ft(
            bbox, label_key, frame_height
        )
        if height_dist is None:
            return round(ground_dist, 1)

        # Elevated signs/lights shouldn't use ground-plane projection directly.
        if label_key in {"traffic light", "stop sign"}:
            return round(height_dist, 1)

        # If bottom of object is clipped by bottom of frame, rely on height prior
        # (capped by ground distance at bottom edge).
        if y2 >= frame_height - 4:
            blended = min(ground_dist, height_dist)
            return round(self._clamp_distance(blended), 1)

        # If top of object is clipped, ground-contact row is still reliable.
        if y1 <= 4:
            return round(ground_dist, 1)

        # Smooth fusion: object height prior is pitch-invariant when unclipped,
        # while ground-plane distance stabilizes wide/crouched objects.
        blended = 0.25 * ground_dist + 0.75 * height_dist
        return round(self._clamp_distance(blended), 1)

    @staticmethod
    def format_distance_feet(distance_ft):
        """Format distance in feet for clear, natural spoken alerts."""
        if distance_ft is None:
            return ""

        if distance_ft < 10.0:
            rounded = round(distance_ft * 2.0) / 2.0
            if abs(rounded - round(rounded)) < 1e-6:
                val = int(round(rounded))
                return "1 foot" if val == 1 else f"{val} feet"
            return f"{rounded:.1f} feet"

        val = int(round(distance_ft))
        return f"{val} feet"

    def annotate_detection(self, detection, frame_shape):
        """Return a copy of `detection` enriched with distance_ft, distance_m, and distance_text."""
        bbox = detection.get("bbox")
        if bbox is None:
            return detection

        label = detection.get("label")
        dist_ft = self.estimate_bbox_distance_ft(bbox, frame_shape, label=label)
        if dist_ft is None:
            return detection

        enriched = detection.copy()
        enriched["distance_ft"] = dist_ft
        enriched["distance_m"] = round(dist_ft / self.FEET_PER_METER, 2)
        enriched["distance_text"] = self.format_distance_feet(dist_ft)
        return enriched

    def annotate_detections(self, detections, frame_shape):
        return [self.annotate_detection(d, frame_shape) for d in detections]
