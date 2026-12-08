import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audio.warning_generator import WarningGenerator
from perception.depth_estimator import DepthEstimator
from perception.structure_analyzer import StructureAnalyzer
from perception.surface_hazard_detector import SurfaceHazardDetector
from reasoning.hazard_prioritizer import HazardPrioritizer
from reasoning.spatial_analyzer import SpatialAnalyzer


class TestDepthEstimator(unittest.TestCase):
    def setUp(self):
        self.estimator = DepthEstimator(
            camera_height_ft=3.5,
            camera_pitch_deg=16.0,
            horizontal_fov_deg=65.0,
        )

    def test_ground_distance_decreases_lower_in_frame(self):
        frame_shape = (640, 640, 3)
        far_dist = self.estimator.estimate_bbox_distance_ft(
            [280, 340, 360, 380], frame_shape, label="pothole"
        )
        near_dist = self.estimator.estimate_bbox_distance_ft(
            [260, 540, 380, 620], frame_shape, label="pothole"
        )
        self.assertIsNotNone(far_dist)
        self.assertIsNotNone(near_dist)
        self.assertGreater(far_dist, near_dist)
        self.assertLess(near_dist, 4.0)
        self.assertGreaterEqual(near_dist, 1.0)
        self.assertLessEqual(far_dist, 80.0)

    def test_person_clipped_bottom_uses_width_prior(self):
        frame_shape = (640, 640, 3)
        # Seated/close person ~2.5 ft away on 4:3 webcam (width ~350 px, clipped bottom)
        close_dist = self.estimator.estimate_bbox_distance_ft(
            [145, 160, 495, 639],
            frame_shape,
            label="person",
            original_shape=(480, 640),
        )
        self.assertGreaterEqual(close_dist, 1.8)
        self.assertLessEqual(close_dist, 3.2)

        # Person ~5 ft away (width ~175 px, clipped bottom)
        mid_dist = self.estimator.estimate_bbox_distance_ft(
            [232, 200, 407, 639],
            frame_shape,
            label="person",
            original_shape=(480, 640),
        )
        self.assertGreaterEqual(mid_dist, 4.2)
        self.assertLessEqual(mid_dist, 5.8)

    def test_aspect_ratio_correction_for_16_9_video(self):
        frame_shape = (640, 640, 3)
        # Car ~45 ft away in 1920x1080 video resized to 640x640
        car_dist = self.estimator.estimate_bbox_distance_ft(
            [10, 370, 90, 465],
            frame_shape,
            label="car",
            original_shape=(1080, 1920),
        )
        self.assertGreaterEqual(car_dist, 35.0)
        self.assertLessEqual(car_dist, 55.0)

    def test_format_distance_feet(self):
        self.assertEqual(DepthEstimator.format_distance_feet(1.0), "1 foot")
        self.assertEqual(DepthEstimator.format_distance_feet(3.4), "3.5 feet")
        self.assertEqual(DepthEstimator.format_distance_feet(6.0), "6 feet")
        self.assertEqual(DepthEstimator.format_distance_feet(12.4), "12 feet")


class TestStructureAnalyzer(unittest.TestCase):
    def setUp(self):
        self.depth = DepthEstimator()
        self.analyzer = StructureAnalyzer(
            depth_estimator=self.depth, min_confirm_frames=1
        )
        self.h, self.w = 360, 640

    def test_detects_blocking_wall_with_distance(self):
        walkable = np.zeros((self.h, self.w), dtype=np.uint8)
        wall = np.zeros((self.h, self.w), dtype=np.uint8)

        # Floor in bottom portion up to y=225, wall directly ahead above y=225.
        walkable[225:, :] = 1
        wall[40:225, 120:520] = 1

        walls = self.analyzer.detect_walls(wall, walkable, (self.h, self.w, 3))
        self.assertTrue(len(walls) >= 1)
        self.assertTrue(walls[0]["is_blocking"])
        self.assertEqual(walls[0]["horizontal_position"], "centre")
        self.assertGreater(walls[0]["distance_ft"], 2.0)

    def test_detects_left_turn(self):
        walkable = np.zeros((self.h, self.w), dtype=np.uint8)
        wall = np.zeros((self.h, self.w), dtype=np.uint8)

        # Corridor straight near user, blocked straight ahead at y=180, opens left.
        walkable[220:, 200:440] = 1
        walkable[160:260, 20:260] = 1
        wall[40:190, 220:580] = 1

        turns = self.analyzer.detect_turns(
            walkable, wall, (self.h, self.w, 3), has_blocking_wall=True
        )
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["label"], "left_turn")
        self.assertIn("distance_ft", turns[0])

    def test_detects_right_turn(self):
        walkable = np.zeros((self.h, self.w), dtype=np.uint8)
        wall = np.zeros((self.h, self.w), dtype=np.uint8)

        walkable[220:, 200:440] = 1
        walkable[160:260, 380:620] = 1
        wall[40:190, 60:420] = 1

        turns = self.analyzer.detect_turns(
            walkable, wall, (self.h, self.w, 3), has_blocking_wall=True
        )
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["label"], "right_turn")

    def test_detects_dead_end(self):
        walkable = np.zeros((self.h, self.w), dtype=np.uint8)
        wall = np.zeros((self.h, self.w), dtype=np.uint8)

        walkable[240:, 150:490] = 1
        wall[40:235, 40:600] = 1

        turns = self.analyzer.detect_turns(
            walkable, wall, (self.h, self.w, 3), has_blocking_wall=True
        )
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["label"], "dead_end")

    def test_detects_convex_and_concave_corners(self):
        # 1. Convex corner: wall on left ends at x=280, deep walkable path on right.
        walkable = np.zeros((self.h, self.w), dtype=np.uint8)
        wall = np.zeros((self.h, self.w), dtype=np.uint8)
        bgr = np.full((self.h, self.w, 3), 180, dtype=np.uint8)

        wall[40:255, 20:280] = 1
        walkable[255:, 20:280] = 1
        walkable[120:, 280:600] = 1
        bgr[40:255, 20:280] = 60  # Strong vertical edge at x=280.

        corners = self.analyzer.detect_corners(
            wall, walkable, (self.h, self.w, 3), frame_bgr=bgr
        )
        self.assertTrue(len(corners) >= 1)
        self.assertEqual(corners[0]["corner_type"], "right_corner")
        self.assertAlmostEqual(corners[0]["point"][0], 280, delta=25)
        self.assertIn("distance_ft", corners[0])

        # 2. Concave inside corner: angled side wall meets flat front wall at x=320.
        wall2 = np.zeros((self.h, self.w), dtype=np.uint8)
        walkable2 = np.zeros((self.h, self.w), dtype=np.uint8)
        bgr2 = np.full((self.h, self.w, 3), 160, dtype=np.uint8)
        for x in range(40, 600):
            y_base = 335 - int(0.32 * (x - 40)) if x < 320 else 250
            wall2[40:y_base, x] = 1
            walkable2[y_base:, x] = 1
        bgr2[40:250, 40:320] = 70
        bgr2[40:250, 320:600] = 140

        corners2 = self.analyzer.detect_corners(
            wall2, walkable2, (self.h, self.w, 3), frame_bgr=bgr2
        )
        self.assertTrue(len(corners2) >= 1)
        self.assertEqual(corners2[0]["corner_type"], "inside_corner")


class TestWarningAndSpatialPipeline(unittest.TestCase):
    def test_warnings_include_feet(self):
        wg = WarningGenerator()
        obj = {
            "label": "person",
            "priority": "high",
            "horizontal_position": "centre",
            "vertical_position": "middle",
            "relative_size": 0.08,
            "distance_ft": 5.5,
            "distance_text": "5.5 feet",
            "motion_status": "moving",
            "direction": "approaching",
        }
        msg = wg.generate(obj)
        self.assertIn("5.5 feet", msg)
        self.assertIn("person", msg)

        pothole_msg = wg.generate_surface_warning(
            {"label": "pothole", "distance_ft": 6.0, "distance_text": "6 feet", "horizontal_position": "centre"}
        )
        self.assertIn("6 feet", pothole_msg)
        self.assertIn("pothole", pothole_msg.lower())

        wall_msg = wg.generate_structure_warning(
            {"label": "wall", "is_blocking": True, "distance_ft": 4.0, "distance_text": "4 feet", "horizontal_position": "centre"}
        )
        self.assertIn("4 feet", wall_msg)
        self.assertIn("Wall", wall_msg)

        turn_msg = wg.generate_structure_warning(
            {"label": "left_turn", "distance_ft": 9.0, "distance_text": "9 feet"}
        )
        self.assertIn("9 feet", turn_msg)
        self.assertIn("Left turn", turn_msg)

    def test_spatial_and_prioritizer_with_distance(self):
        spatial = SpatialAnalyzer()
        prioritizer = HazardPrioritizer()
        tracked = [
            {"track_id": 1, "label": "person", "bbox": [250, 260, 390, 560], "confidence": 0.9}
        ]
        s_objs = spatial.analyze(tracked, (640, 640, 3))
        self.assertIn("distance_ft", s_objs[0])
        self.assertIn("distance_text", s_objs[0])
        hazards = prioritizer.analyze(s_objs, (640, 640, 3), timestamp=1.0)
        self.assertEqual(len(hazards), 1)
        self.assertGreater(hazards[0]["proximity_score"], 0.5)

    def test_surface_detector_runs_on_test_image(self):
        detector = SurfaceHazardDetector(confidence_threshold=0.25)
        img_path = next(
            Path(PROJECT_ROOT / "data" / "surface_hazards_yolo" / "images" / "test").glob("*.jpg")
        )
        img = cv2.imread(str(img_path))
        detections = detector.detect(img)
        self.assertIsInstance(detections, list)
        for d in detections:
            self.assertIn("distance_ft", d)
            self.assertIn("distance_text", d)
            self.assertIn("horizontal_position", d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
