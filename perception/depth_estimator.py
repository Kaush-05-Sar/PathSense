import math


class DepthEstimator:
    """
    Estimates approximate physical distance in feet (and meters) between the
    user/camera and detected obstacles using aspect-aware pinhole camera
    geometry, real-world object width/height priors, and calibrated
    ground-plane projection.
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

    # Typical real-world front/facing widths (in feet).
    # Width priors stay accurate even when a seated/close person is cropped vertically.
    OBJECT_WIDTH_PRIORS_FT = {
        "person": 1.75,
        "bicycle": 2.0,
        "car": 6.0,
        "motorcycle": 2.5,
        "bus": 8.2,
        "truck": 7.8,
        "bench": 4.5,
        "chair": 1.8,
        "suitcase": 1.5,
        "backpack": 1.15,
        "handbag": 1.0,
        "traffic light": 1.2,
        "stop sign": 2.5,
        "fire hydrant": 1.2,
        "potted plant": 1.5,
        "parking meter": 0.8,
    }

    # Vehicle / tall pole classes whose height is stable across viewing yaw,
    # whereas width changes dramatically between front and side views.
    HEIGHT_DOMINANT_CLASSES = {
        "car",
        "bus",
        "truck",
        "motorcycle",
        "bicycle",
        "traffic light",
        "stop sign",
        "fire hydrant",
        "parking meter",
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
        "turn_ahead",
        "dead_end",
    }

    def __init__(
        self,
        camera_height_ft=3.5,
        camera_pitch_deg=16.0,
        horizontal_fov_deg=65.0,
        vertical_fov_deg=None,
        min_distance_ft=1.0,
        max_distance_ft=80.0,
    ):
        self.camera_height_ft = float(camera_height_ft)
        self.camera_pitch_deg = float(camera_pitch_deg)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.vertical_fov_deg = (
            float(vertical_fov_deg) if vertical_fov_deg is not None else None
        )
        self.min_distance_ft = float(min_distance_ft)
        self.max_distance_ft = float(max_distance_ft)

    def _focal_lengths_px(self, frame_shape, original_shape=None):
        """
        Compute effective (fx, fy) in the processed frame's pixel coordinates,
        accounting for any aspect-ratio scaling from `original_shape`.
        """
        frame_h, frame_w = frame_shape[:2]
        half_hfov_rad = math.radians(self.horizontal_fov_deg / 2.0)
        fx = (frame_w / 2.0) / max(math.tan(half_hfov_rad), 1e-6)

        if self.vertical_fov_deg is not None:
            half_vfov_rad = math.radians(self.vertical_fov_deg / 2.0)
            fy = (frame_h / 2.0) / max(math.tan(half_vfov_rad), 1e-6)
        else:
            if original_shape is not None and len(original_shape) >= 2:
                orig_h, orig_w = original_shape[:2]
                aspect_wh = orig_w / max(orig_h, 1)
            elif frame_w != frame_h:
                aspect_wh = frame_w / max(frame_h, 1)
            else:
                # Square processed frame without original_shape: assume 4:3 webcam default.
                aspect_wh = 4.0 / 3.0

            # Square physical camera pixels: fy_orig == fx_orig, then scaled to frame_h/frame_w.
            fy = fx * aspect_wh * (frame_h / max(frame_w, 1))
        return fx, fy

    def _clamp_distance(self, distance_ft):
        return max(self.min_distance_ft, min(self.max_distance_ft, distance_ft))

    def estimate_ground_point_distance_ft(
        self, y_px, frame_height, frame_width=None, original_shape=None
    ):
        """
        Project a ground-contact pixel row `y_px` onto the flat ground plane
        ahead of the camera and return distance in feet.
        """
        if frame_height <= 0:
            return None

        width = frame_width if frame_width is not None else frame_height
        _, focal_y = self._focal_lengths_px(
            (frame_height, width), original_shape=original_shape
        )
        principal_y = frame_height / 2.0

        # Positive angle means looking downward below the optical axis.
        ray_angle_rad = math.atan2(y_px - principal_y, focal_y)
        total_depression_rad = math.radians(self.camera_pitch_deg) + ray_angle_rad

        # Above the horizon (angle <= ~1.5 deg), ground-plane projection diverges.
        if total_depression_rad <= math.radians(1.5):
            return self.max_distance_ft

        distance_ft = self.camera_height_ft / math.tan(total_depression_rad)

        # If contact is in the lowest 10% of the frame, smoothly blend down toward
        # close-range foot clearance (~1.5 ft) so near-feet hazards aren't floored at 4+ ft.
        bottom_margin_start = 0.90 * frame_height
        if y_px >= bottom_margin_start:
            t = min(1.0, (y_px - bottom_margin_start) / max(0.10 * frame_height, 1.0))
            close_floor_ft = 1.5
            distance_ft = (1.0 - 0.55 * t) * distance_ft + (0.55 * t) * close_floor_ft

        return self._clamp_distance(distance_ft)

    def estimate_height_prior_distance_ft(
        self, bbox, label, frame_shape, original_shape=None
    ):
        """
        Estimate distance in feet from apparent bounding-box height and a
        typical physical height prior for known object classes.
        """
        prior_height_ft = self.OBJECT_HEIGHT_PRIORS_FT.get(label)
        frame_h = frame_shape[0]
        if prior_height_ft is None or frame_h <= 0:
            return None

        _, y1, _, y2 = bbox
        box_height_px = max(1.0, float(y2 - y1))
        _, focal_y = self._focal_lengths_px(frame_shape, original_shape=original_shape)

        distance_ft = (prior_height_ft * focal_y) / box_height_px
        return self._clamp_distance(distance_ft)

    def estimate_width_prior_distance_ft(
        self, bbox, label, frame_shape, original_shape=None
    ):
        """
        Estimate distance in feet from apparent bounding-box width and a
        typical physical width prior.
        """
        prior_width_ft = self.OBJECT_WIDTH_PRIORS_FT.get(label)
        frame_w = frame_shape[1]
        if prior_width_ft is None or frame_w <= 0:
            return None

        x1, _, x2, _ = bbox
        box_width_px = max(1.0, float(x2 - x1))
        focal_x, _ = self._focal_lengths_px(frame_shape, original_shape=original_shape)

        distance_ft = (prior_width_ft * focal_x) / box_width_px
        return self._clamp_distance(distance_ft)

    def estimate_bbox_distance_ft(
        self, bbox, frame_shape, label=None, original_shape=None
    ):
        """
        Estimate distance in feet to an obstacle given its [x1, y1, x2, y2]
        bounding box and optional class label.
        """
        frame_height, frame_width = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        label_key = (label or "").lower()

        ground_dist = self.estimate_ground_point_distance_ft(
            y2,
            frame_height,
            frame_width=frame_width,
            original_shape=original_shape,
        )
        if ground_dist is None:
            return None

        if label_key in self.GROUND_PLANE_CLASSES:
            # A wall filling a huge area up to the bottom edge is very close (1.5-3.5 ft).
            if label_key == "wall":
                area_ratio = (max(0, x2 - x1) * max(0, y2 - y1)) / max(
                    frame_height * frame_width, 1
                )
                if y2 >= 0.90 * frame_height and area_ratio >= 0.45:
                    ground_dist = min(ground_dist, max(1.5, 4.5 * (1.0 - 0.65 * area_ratio)))
            return round(self._clamp_distance(ground_dist), 1)

        height_dist = self.estimate_height_prior_distance_ft(
            bbox, label_key, frame_shape, original_shape=original_shape
        )
        width_dist = self.estimate_width_prior_distance_ft(
            bbox, label_key, frame_shape, original_shape=original_shape
        )

        if height_dist is None and width_dist is None:
            return round(ground_dist, 1)

        clipped_top = y1 <= 6
        clipped_bottom = y2 >= frame_height - 6
        clipped_left = x1 <= 6
        clipped_right = x2 >= frame_width - 6
        vertically_clipped = clipped_top or clipped_bottom
        horizontally_clipped = clipped_left or clipped_right

        if label_key in self.HEIGHT_DOMINANT_CLASSES:
            if not vertically_clipped and height_dist is not None:
                return round(height_dist, 1)
            if width_dist is not None and not horizontally_clipped:
                return round(width_dist, 1)
            return round(min(ground_dist, height_dist or ground_dist), 1)

        # For person / indoor objects:
        # 1) If vertically clipped (e.g. seated/half-body on webcam), width prior is much more reliable.
        if vertically_clipped and not horizontally_clipped and width_dist is not None:
            return round(width_dist, 1)

        # 2) If clipped both vertically and horizontally, object is right in front of lens.
        if vertically_clipped and horizontally_clipped:
            fill_ratio = (max(0, x2 - x1) * max(0, y2 - y1)) / max(
                frame_height * frame_width, 1
            )
            est = max(1.0, 2.8 * (1.0 - 0.65 * fill_ratio))
            return round(self._clamp_distance(est), 1)

        # 3) For a seated/crouching person (unclipped but wide aspect ratio), prefer width prior.
        if label_key == "person" and width_dist is not None and height_dist is not None:
            fx, fy = self._focal_lengths_px(frame_shape, original_shape=original_shape)
            true_h = max(1.0, (y2 - y1) / max(fy, 1.0))
            true_w = max(1e-3, (x2 - x1) / max(fx, 1.0))
            aspect_hw = true_h / true_w
            if aspect_hw < 2.0:
                return round(width_dist, 1)
            return round(0.60 * height_dist + 0.40 * width_dist, 1)

        if height_dist is not None and width_dist is not None:
            return round(0.55 * height_dist + 0.45 * width_dist, 1)

        return round(height_dist or width_dist or ground_dist, 1)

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

    def annotate_detection(self, detection, frame_shape, original_shape=None):
        """Return a copy of `detection` enriched with distance_ft, distance_m, and distance_text."""
        bbox = detection.get("bbox")
        if bbox is None:
            return detection

        label = detection.get("label")
        dist_ft = self.estimate_bbox_distance_ft(
            bbox, frame_shape, label=label, original_shape=original_shape
        )
        if dist_ft is None:
            return detection

        enriched = detection.copy()
        enriched["distance_ft"] = dist_ft
        enriched["distance_m"] = round(dist_ft / self.FEET_PER_METER, 2)
        enriched["distance_text"] = self.format_distance_feet(dist_ft)
        return enriched

    def annotate_detections(self, detections, frame_shape, original_shape=None):
        return [
            self.annotate_detection(d, frame_shape, original_shape=original_shape)
            for d in detections
        ]
