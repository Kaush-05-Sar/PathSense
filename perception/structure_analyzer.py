from collections import Counter, deque

import cv2
import numpy as np

from perception.depth_estimator import DepthEstimator


class StructureAnalyzer:
    """
    Identifies structural navigation cues — walls, turns, and corners — from
    semantic segmentation masks (walkable + wall/barrier masks) and optional
    frame edge gradients, and estimates their distance in feet.
    """

    def __init__(
        self,
        depth_estimator=None,
        min_wall_area_ratio=0.025,
        min_confirm_frames=1,
        history_size=4,
    ):
        self.depth_estimator = depth_estimator or DepthEstimator()
        self.min_wall_area_ratio = float(min_wall_area_ratio)
        self.min_confirm_frames = int(min_confirm_frames)
        self.turn_history = deque(maxlen=history_size)
        self.corner_history = deque(maxlen=history_size)

        print("Structure analyzer initialized.")

    @staticmethod
    def _horizontal_position(cx, width):
        norm_x = cx / max(width, 1)
        if norm_x < 1.0 / 3.0:
            return "left"
        if norm_x < 2.0 / 3.0:
            return "centre"
        return "right"

    @staticmethod
    def _clean_mask(mask, kernel_size=5):
        mask_u8 = (mask > 0).astype(np.uint8)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        return opened

    def detect_walls(self, wall_mask, walkable_mask, frame_shape, original_shape=None):
        """
        Extract wall/barrier regions with bounding boxes, corridor/side
        classification, and estimated distance in feet.
        """
        height, width = frame_shape[:2]
        cleaned = self._clean_mask(wall_mask, kernel_size=5)
        walk = (walkable_mask > 0).astype(np.uint8)

        # Restrict to walls that descend into the navigable lower-mid zone
        # so distant skyline/rooftop bridges do not merge left & right walls.
        lower_wall = cleaned.copy()
        lower_wall[: int(0.25 * height), :] = 0

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            lower_wall, connectivity=8
        )

        min_area = max(500, int(self.min_wall_area_ratio * height * width))
        center_left = int(0.32 * width)
        center_right = int(0.68 * width)
        center_w = max(1, center_right - center_left)

        walls = []

        for comp_id in range(1, num_labels):
            x, y, w, h, area = stats[comp_id]
            if area < min_area or h < int(0.10 * height) or w < max(24, int(0.05 * width)):
                continue

            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
            comp_mask = labels == comp_id

            # Check if wall genuinely blocks the forward center corridor.
            center_slice = comp_mask[:, center_left:center_right]
            center_cols_with_wall = np.any(center_slice, axis=0)
            center_col_coverage = float(np.mean(center_cols_with_wall))

            is_front = False
            y_base = y2

            if center_col_coverage >= 0.45:
                col_bottoms = [
                    int(np.where(center_slice[:, col])[0][-1])
                    for col in range(center_slice.shape[1])
                    if center_cols_with_wall[col]
                ]
                c_y_base = int(np.median(col_bottoms))
                # Confirm the wall sits in the navigable foreground/midground
                # (not a distant skyline building) and is dense right above its base.
                band_top = max(0, c_y_base - int(0.15 * height))
                band_density = float(np.mean(center_slice[band_top:c_y_base, :])) if c_y_base > band_top else 0.0
                walk_above = float(np.mean(walk[max(0, c_y_base - 15) : c_y_base, center_left:center_right]))
                walk_below = float(np.mean(walk[c_y_base : min(height, c_y_base + 24), center_left:center_right]))
                if c_y_base >= int(0.55 * height) and band_density >= 0.40 and walk_above < 0.25 and (walk_below >= 0.30 or c_y_base >= int(0.90 * height)):
                    is_front = True
                    y_base = c_y_base

            if is_front:
                horizontal_pos = "centre"
                wall_role = "wall_ahead"
            else:
                cols_with_wall = np.any(comp_mask, axis=0)
                col_bottoms = [
                    int(np.where(comp_mask[:, col])[0][-1])
                    for col in range(comp_mask.shape[1])
                    if cols_with_wall[col]
                ]
                y_base = int(np.median(col_bottoms)) if col_bottoms else y2
                if y_base < int(0.45 * height):
                    continue
                cx = float(centroids[comp_id][0])
                horizontal_pos = self._horizontal_position(cx, width)
                # Side walls that span most of image width via skyline are ignored unless blocking.
                if w > 0.75 * width:
                    continue
                wall_role = "side_wall"

            # Verify wall meets ground/walkable surface (or reaches near bottom of frame).
            below_start = min(height - 1, y_base)
            below_end = min(height, y_base + int(0.12 * height))
            ground_contact_ratio = (
                float(np.mean(walk[below_start:below_end, x1:x2]))
                if below_end > below_start and x2 > x1
                else 0.0
            )
            if ground_contact_ratio < 0.08 and y_base < int(0.88 * height):
                continue

            distance_ft = self.depth_estimator.estimate_ground_point_distance_ft(
                y_base, height, frame_width=width, original_shape=original_shape
            )
            area_ratio = float(area) / max(height * width, 1)
            if y_base >= 0.90 * height and area_ratio >= 0.45:
                distance_ft = min(distance_ft, max(1.5, 4.5 * (1.0 - 0.65 * area_ratio)))
            distance_text = self.depth_estimator.format_distance_feet(distance_ft)

            confidence = min(
                0.98,
                round(
                    0.55
                    + 0.30 * min(1.0, area / (0.15 * height * width))
                    + 0.15 * ground_contact_ratio,
                    3,
                ),
            )

            walls.append(
                {
                    "label": "wall",
                    "wall_role": wall_role,
                    "is_blocking": bool(is_front),
                    "horizontal_position": horizontal_pos,
                    "bbox": [x1, y1, x2, y2],
                    "y_base": y_base,
                    "area_ratio": round(float(area) / (height * width), 4),
                    "confidence": confidence,
                    "distance_ft": round(distance_ft, 1),
                    "distance_m": round(distance_ft / DepthEstimator.FEET_PER_METER, 2),
                    "distance_text": distance_text,
                }
            )

        walls.sort(
            key=lambda item: (
                0 if item["is_blocking"] else 1,
                item["distance_ft"],
            )
        )
        return walls

    def _find_forward_stop_row(self, walkable_mask, wall_mask):
        """
        Scan upward in the center corridor to find where straight walkable
        space ends or meets a wall/barrier.
        """
        height, width = walkable_mask.shape
        c_left = int(0.36 * width)
        c_right = int(0.64 * width)

        start_y = int(0.92 * height)
        end_y = int(0.30 * height)

        row_walk = np.mean(walkable_mask[:, c_left:c_right] > 0, axis=1)
        row_wall = np.mean(wall_mask[:, c_left:c_right] > 0, axis=1)

        if np.mean(row_walk[int(0.75 * height) : int(0.95 * height)]) < 0.20:
            return None

        consecutive_blocked = 0
        min_consecutive = max(8, int(0.025 * height))

        for y in range(start_y, end_y, -1):
            if row_walk[y] < 0.20 or row_wall[y] > 0.45:
                consecutive_blocked += 1
                if consecutive_blocked >= min_consecutive:
                    return min(height - 1, y + min_consecutive)
            else:
                consecutive_blocked = 0

        return None

    def detect_turns(
        self,
        walkable_mask,
        wall_mask,
        frame_shape,
        has_blocking_wall=False,
        original_shape=None,
    ):
        """
        Detect left turns, right turns, T-junctions, and dead ends ahead
        along the static walkable path, with distance in feet.
        """
        height, width = frame_shape[:2]
        walk = (walkable_mask > 0).astype(np.uint8)
        wall = (wall_mask > 0).astype(np.uint8)

        near_y1, near_y2 = int(0.75 * height), int(0.95 * height)
        mid_y1, mid_y2 = int(0.50 * height), int(0.75 * height)
        far_y1, far_y2 = int(0.35 * height), int(0.55 * height)

        left_x2 = int(0.35 * width)
        right_x1 = int(0.65 * width)

        near_walk = float(np.mean(walk[near_y1:near_y2, :]))
        if near_walk < 0.15:
            self.turn_history.append(None)
            return []

        y_stop = self._find_forward_stop_row(walk, wall)
        center_far_walk = float(np.mean(walk[far_y1:far_y2, left_x2:right_x1]))

        detected_turn = None

        # Case 1: Forward path terminates / hits wall or turn junction.
        if y_stop is not None and int(0.38 * height) <= y_stop <= int(0.78 * height) and center_far_walk < 0.20:
            band_top = max(int(0.32 * height), y_stop - int(0.18 * height))
            band_bot = min(int(0.88 * height), y_stop + int(0.05 * height))
            if band_bot <= band_top:
                band_top, band_bot = mid_y1, mid_y2

            left_open = float(np.mean(walk[band_top:band_bot, :left_x2]))
            right_open = float(np.mean(walk[band_top:band_bot, right_x1:]))
            wall_immediate = float(
                np.mean(wall[max(0, y_stop - int(0.08 * height)) : y_stop + 4, left_x2:right_x1])
            )

            turn_y = y_stop
            if left_open >= 0.22 and left_open > right_open + 0.12:
                detected_turn = ("left_turn", "left", turn_y, min(0.95, 0.55 + left_open))
            elif right_open >= 0.22 and right_open > left_open + 0.12:
                detected_turn = ("right_turn", "right", turn_y, min(0.95, 0.55 + right_open))
            elif left_open >= 0.25 and right_open >= 0.25:
                detected_turn = ("turn_ahead", "centre", turn_y, 0.75)
            elif (
                has_blocking_wall
                and y_stop >= int(0.58 * height)
                and wall_immediate >= 0.60
                and left_open < 0.18
                and right_open < 0.18
            ):
                walk_below_stop = float(np.mean(walk[y_stop : min(height, y_stop + 24), left_x2:right_x1]))
                if walk_below_stop >= 0.35:
                    detected_turn = ("dead_end", "centre", turn_y, min(0.95, 0.55 + wall_immediate))

        # Case 2: Continuous path curving significantly left or right ahead.
        if detected_turn is None:
            near_cols = np.where(walk[near_y1:near_y2, :] > 0)[1]
            far_band = walk[far_y1:mid_y2, :]
            far_rows, far_cols = np.where(far_band > 0)
            far_ratio = float(np.mean(far_band))

            if len(near_cols) > 20 and len(far_cols) > 20 and far_ratio >= 0.12:
                near_cx = float(np.mean(near_cols))
                far_cx = float(np.mean(far_cols))
                shift_ratio = (far_cx - near_cx) / max(width, 1)

                if shift_ratio <= -0.18:
                    turn_y = far_y1 + int(np.percentile(far_rows, 70))
                    detected_turn = (
                        "left_turn",
                        "left",
                        turn_y,
                        min(0.90, 0.50 + abs(shift_ratio)),
                    )
                elif shift_ratio >= 0.18:
                    turn_y = far_y1 + int(np.percentile(far_rows, 70))
                    detected_turn = (
                        "right_turn",
                        "right",
                        turn_y,
                        min(0.90, 0.50 + abs(shift_ratio)),
                    )

        turn_label = detected_turn[0] if detected_turn is not None else None
        self.turn_history.append(turn_label)

        if detected_turn is None:
            return []

        if self.min_confirm_frames > 1:
            counts = Counter(t for t in self.turn_history if t is not None)
            if counts.get(turn_label, 0) < self.min_confirm_frames:
                return []

        label, direction, turn_y, conf = detected_turn
        distance_ft = self.depth_estimator.estimate_ground_point_distance_ft(
            turn_y, height, frame_width=width, original_shape=original_shape
        )
        distance_text = self.depth_estimator.format_distance_feet(distance_ft)

        if direction == "left":
            bbox = [0, max(0, turn_y - int(0.15 * height)), int(0.55 * width), min(height, turn_y + 15)]
        elif direction == "right":
            bbox = [int(0.45 * width), max(0, turn_y - int(0.15 * height)), width, min(height, turn_y + 15)]
        else:
            bbox = [int(0.25 * width), max(0, turn_y - int(0.15 * height)), int(0.75 * width), min(height, turn_y + 15)]

        return [
            {
                "label": label,
                "direction": direction,
                "horizontal_position": direction,
                "bbox": bbox,
                "y_base": int(turn_y),
                "confidence": round(float(conf), 3),
                "distance_ft": round(distance_ft, 1),
                "distance_m": round(distance_ft / DepthEstimator.FEET_PER_METER, 2),
                "distance_text": distance_text,
            }
        ]

    def _vertical_edge_strength(self, frame_bgr, height, width):
        if frame_bgr is None:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        if sobel_x.shape[:2] != (height, width):
            sobel_x = cv2.resize(sobel_x, (width, height))
        band = sobel_x[int(0.15 * height) : int(0.85 * height), :]
        col_energy = np.mean(band, axis=0)
        max_e = float(np.max(col_energy)) if col_energy.size else 1.0
        if max_e > 1e-6:
            col_energy = col_energy / max_e
        return col_energy

    def detect_corners(
        self,
        wall_mask,
        walkable_mask,
        frame_shape,
        frame_bgr=None,
        original_shape=None,
    ):
        """
        Detect convex (turning) corners where a wall ends beside open walkable
        space, and concave (inside) corners where two walls meet on a walkable floor.
        """
        height, width = frame_shape[:2]
        wall = self._clean_mask(wall_mask, kernel_size=5)
        walk = (walkable_mask > 0).astype(np.uint8)

        if np.mean(wall) < 0.02:
            self.corner_history.append(0)
            return []

        roi_top = int(0.10 * height)
        roi_bot = int(0.92 * height)
        wall_roi = wall[roi_top:roi_bot, :]

        wall_height_col = np.mean(wall_roi > 0, axis=0)

        wall_bottom = np.full(width, -1, dtype=np.int32)
        walk_top = np.full(width, height, dtype=np.int32)

        for x in range(width):
            w_rows = np.where(wall_roi[:, x] > 0)[0]
            if len(w_rows) > 0:
                wall_bottom[x] = int(w_rows[-1]) + roi_top

            f_rows = np.where(walk[int(0.25 * height) : int(0.96 * height), x] > 0)[0]
            if len(f_rows) > 0:
                walk_top[x] = int(f_rows[0]) + int(0.25 * height)

        edge_strength = self._vertical_edge_strength(frame_bgr, height, width)

        dw = max(12, int(0.03 * width))
        margin_x = max(dw + 4, int(0.08 * width))
        candidates = []

        def _has_ground_contact(cx, y_base):
            if y_base < int(0.68 * height):
                return False
            x_a = max(0, cx - 12)
            x_b = min(width, cx + 12)
            y_a = max(0, y_base)
            y_b = min(height, y_base + max(10, int(0.03 * height)))
            if y_b <= y_a or x_b <= x_a:
                return False
            return float(np.mean(walk[y_a:y_b, x_a:x_b])) >= 0.45

        # 1. Convex corners: wall height drops sharply into deep walkable space.
        for x in range(margin_x, width - margin_x):
            left_w = float(np.mean(wall_height_col[x - dw : x]))
            right_w = float(np.mean(wall_height_col[x + 1 : x + 1 + dw]))

            left_walk_top = float(np.median(walk_top[x - dw : x]))
            right_walk_top = float(np.median(walk_top[x + 1 : x + 1 + dw]))

            if (
                left_w >= 0.25
                and right_w <= 0.08
                and (left_walk_top - right_walk_top) >= 0.08 * height
            ):
                valid = wall_bottom[x - dw : x][wall_bottom[x - dw : x] > 0]
                if len(valid) == 0:
                    continue
                y_base = int(np.median(valid))
                if _has_ground_contact(x, y_base):
                    score = (left_w - right_w) + 0.5 * ((left_walk_top - right_walk_top) / height)
                    if edge_strength is not None:
                        score += 0.25 * float(np.max(edge_strength[max(0, x - 4) : min(width, x + 5)]))
                    candidates.append((score, x, y_base, "right_corner"))

            elif (
                right_w >= 0.25
                and left_w <= 0.08
                and (right_walk_top - left_walk_top) >= 0.08 * height
            ):
                valid = wall_bottom[x + 1 : x + 1 + dw][wall_bottom[x + 1 : x + 1 + dw] > 0]
                if len(valid) == 0:
                    continue
                y_base = int(np.median(valid))
                if _has_ground_contact(x, y_base):
                    score = (right_w - left_w) + 0.5 * ((right_walk_top - left_walk_top) / height)
                    if edge_strength is not None:
                        score += 0.25 * float(np.max(edge_strength[max(0, x - 4) : min(width, x + 5)]))
                    candidates.append((score, x, y_base, "left_corner"))

        # 2. Concave (inside) corners: floor-wall baseline slope bends sharply.
        slope_win = max(18, int(0.05 * width))
        for x in range(margin_x + slope_win, width - margin_x - slope_win, 4):
            left_slice = wall_bottom[x - slope_win : x - 2]
            right_slice = wall_bottom[x + 2 : x + slope_win]
            if np.sum(left_slice > 0) < slope_win * 0.8 or np.sum(right_slice > 0) < slope_win * 0.8:
                continue
            y_base = int(wall_bottom[x])
            if not _has_ground_contact(x, y_base):
                continue

            lx = np.arange(len(left_slice), dtype=np.float32)
            rx = np.arange(len(right_slice), dtype=np.float32)
            slope_l = float(np.polyfit(lx, left_slice.astype(np.float32), 1)[0])
            slope_r = float(np.polyfit(rx, right_slice.astype(np.float32), 1)[0])
            slope_diff = abs(slope_l - slope_r)

            if slope_diff >= 0.30 and (abs(slope_l) >= 0.22 or abs(slope_r) >= 0.22):
                edge_boost = 0.0
                if edge_strength is not None:
                    local_edge = float(np.max(edge_strength[max(0, x - 5) : min(width, x + 6)]))
                    if local_edge < 0.30:
                        continue
                    edge_boost = 0.25 * local_edge
                score = min(1.0, 0.45 + 0.35 * slope_diff + edge_boost)
                candidates.append((score, x, y_base, "inside_corner"))

        candidates.sort(key=lambda c: c[0], reverse=True)
        selected = []
        min_sep = max(45, int(0.15 * width))

        for score, cx, y_base, corner_type in candidates:
            if any(abs(cx - s[1]) < min_sep for s in selected):
                continue
            selected.append((score, cx, y_base, corner_type))
            if len(selected) >= 2:
                break

        self.corner_history.append(1 if selected else 0)
        if self.min_confirm_frames > 1 and sum(self.corner_history) < self.min_confirm_frames:
            return []

        corners = []
        half_box_w = max(20, int(0.05 * width))
        for score, cx, y_base, corner_type in selected:
            col_wall_rows = np.where(wall_roi[:, cx] > 0)[0]
            if len(col_wall_rows) > 0:
                y_top = int(col_wall_rows[0]) + roi_top
            else:
                y_top = max(0, y_base - int(0.30 * height))

            x1 = max(0, cx - half_box_w)
            x2 = min(width, cx + half_box_w)
            y1 = max(0, y_top)
            y2 = min(height, y_base)

            distance_ft = self.depth_estimator.estimate_ground_point_distance_ft(
                y_base, height, frame_width=width, original_shape=original_shape
            )
            distance_text = self.depth_estimator.format_distance_feet(distance_ft)

            corners.append(
                {
                    "label": "corner",
                    "corner_type": corner_type,
                    "horizontal_position": self._horizontal_position(cx, width),
                    "point": [int(cx), int(y_base)],
                    "bbox": [x1, y1, x2, y2],
                    "confidence": round(min(0.95, float(score)), 3),
                    "distance_ft": round(distance_ft, 1),
                    "distance_m": round(distance_ft / DepthEstimator.FEET_PER_METER, 2),
                    "distance_text": distance_text,
                }
            )

        corners.sort(key=lambda c: c["distance_ft"])
        return corners

    def analyze(
        self,
        walkable_mask,
        wall_mask,
        frame_shape,
        free_space_mask=None,
        frame_bgr=None,
        original_shape=None,
    ):
        """
        Run full structural analysis for walls, turns, and corners.
        """
        walls = self.detect_walls(
            wall_mask, walkable_mask, frame_shape, original_shape=original_shape
        )
        has_blocking_wall = any(w.get("is_blocking") for w in walls)
        turns = self.detect_turns(
            walkable_mask,
            wall_mask,
            frame_shape,
            has_blocking_wall=has_blocking_wall,
            original_shape=original_shape,
        )
        corners = self.detect_corners(
            wall_mask,
            walkable_mask,
            frame_shape,
            frame_bgr=frame_bgr,
            original_shape=original_shape,
        )

        return {
            "walls": walls,
            "turns": turns,
            "corners": corners,
        }
