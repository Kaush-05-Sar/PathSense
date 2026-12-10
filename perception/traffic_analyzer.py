from collections import Counter, deque

import cv2
import numpy as np

from perception.depth_estimator import DepthEstimator


class TrafficAnalyzer:
    """
    Analyzes traffic light color states (red / yellow / green) from detected
    traffic light crops and detects zebra crosswalks in the lower walkable
    region of the frame.
    """

    def __init__(self, depth_estimator=None):
        self.depth_estimator = depth_estimator or DepthEstimator()
        self._state_history = {}
        print("Traffic analyzer initialized.")

    @staticmethod
    def classify_traffic_light_color(frame_bgr, bbox):
        """
        Classify a traffic light crop as 'red', 'yellow', 'green', or 'unknown'
        using HSV color thresholding.
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        if x2 - x1 < 4 or y2 - y1 < 6:
            return "unknown"

        crop = frame_bgr[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        red_mask_low = cv2.inRange(hsv, (0, 90, 90), (10, 255, 255))
        red_mask_high = cv2.inRange(hsv, (165, 90, 90), (180, 255, 255))
        red_pixels = int(np.count_nonzero(red_mask_low | red_mask_high))

        yellow_mask = cv2.inRange(hsv, (15, 90, 90), (35, 255, 255))
        yellow_pixels = int(np.count_nonzero(yellow_mask))

        green_mask = cv2.inRange(hsv, (40, 70, 70), (95, 255, 255))
        green_pixels = int(np.count_nonzero(green_mask))

        total_pixels = max(1, crop.shape[0] * crop.shape[1])
        counts = {
            "red": red_pixels,
            "yellow": yellow_pixels,
            "green": green_pixels,
        }
        best_color, best_count = max(counts.items(), key=lambda item: item[1])

        if best_count / total_pixels < 0.03:
            return "unknown"

        return best_color

    def detect_crosswalk(self, frame_bgr, walkable_mask=None, original_shape=None):
        """
        Detect zebra crosswalk striping in the lower walkable region of the frame.
        """
        h, w = frame_bgr.shape[:2]
        y_start = int(h * 0.55)
        roi_bgr = frame_bgr[y_start:, :]

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, (0, 0, 175), (180, 65, 255))

        if walkable_mask is not None:
            walk_roi = walkable_mask[y_start:, :]
            white_mask = cv2.bitwise_and(white_mask, white_mask, mask=walk_roi.astype(np.uint8))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)

        stripe_boxes = []
        roi_area = max(1, roi_bgr.shape[0] * roi_bgr.shape[1])
        min_stripe_area = max(40, int(roi_area * 0.002))
        max_stripe_area = int(roi_area * 0.08)

        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_stripe_area or area > max_stripe_area:
                continue

            sx = int(stats[comp_id, cv2.CC_STAT_LEFT])
            sy = int(stats[comp_id, cv2.CC_STAT_TOP])
            sw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            sh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

            aspect = max(sw, sh) / max(1, min(sw, sh))
            if aspect < 1.4:
                continue

            stripe_boxes.append((sx, sy + y_start, sx + sw, sy + sh + y_start))

        if len(stripe_boxes) < 3:
            return {
                "detected": False,
                "bbox": None,
                "stripe_count": len(stripe_boxes),
                "distance_ft": None,
                "distance_text": "",
            }

        x1 = min(b[0] for b in stripe_boxes)
        y1 = min(b[1] for b in stripe_boxes)
        x2 = max(b[2] for b in stripe_boxes)
        y2 = max(b[3] for b in stripe_boxes)
        bbox = [x1, y1, x2, y2]

        dist_ft = self.depth_estimator.estimate_ground_point_distance_ft(
            y2, h, frame_width=w, original_shape=original_shape
        )
        if dist_ft is not None:
            dist_ft = round(dist_ft, 1)

        return {
            "detected": True,
            "bbox": bbox,
            "stripe_count": len(stripe_boxes),
            "distance_ft": dist_ft,
            "distance_text": self.depth_estimator.format_distance_feet(dist_ft) if dist_ft else "",
        }

    def analyze(self, frame_bgr, tracked_objects, walkable_mask=None, original_shape=None):
        traffic_lights = []
        active_ids = set()
        for obj in tracked_objects:
            if obj.get("label") != "traffic light":
                continue

            track_id = obj.get("track_id")
            raw_state = self.classify_traffic_light_color(frame_bgr, obj["bbox"])
            state = raw_state
            if track_id is not None:
                active_ids.add(track_id)
                history = self._state_history.setdefault(track_id, deque(maxlen=3))
                if raw_state != "unknown":
                    history.append(raw_state)
                counts = Counter(history)
                state, count = counts.most_common(1)[0] if counts else ("unknown", 0)
                if count < 2:
                    state = "unknown"
            dist_ft = self.depth_estimator.estimate_bbox_distance_ft(
                obj["bbox"],
                frame_bgr.shape,
                label="traffic light",
                original_shape=original_shape
            )
            traffic_lights.append({
                "track_id": track_id,
                "bbox": obj["bbox"],
                "state": state,
                "distance_ft": dist_ft,
                "distance_text": self.depth_estimator.format_distance_feet(dist_ft) if dist_ft else "",
            })
            obj["light_state"] = state

        for track_id in list(self._state_history):
            if track_id not in active_ids:
                del self._state_history[track_id]

        crosswalk = self.detect_crosswalk(
            frame_bgr, walkable_mask=walkable_mask, original_shape=original_shape
        )

        return {
            "traffic_lights": traffic_lights,
            "crosswalk": crosswalk,
        }

