
import cv2
import sys
import time
import threading

# --------------------------------------------------
# MODULE IMPORTS
# --------------------------------------------------

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor

from perception.object_tracker import ObjectTracker
from perception.path_segmenter import PathSegmenter
from perception.stair_detector import StairDetector
from perception.surface_hazard_detector import SurfaceHazardDetector
from perception.depth_estimator import DepthEstimator
from perception.structure_analyzer import StructureAnalyzer
from perception.traffic_analyzer import TrafficAnalyzer

from reasoning.spatial_analyzer import SpatialAnalyzer
from reasoning.motion_analyzer import MotionAnalyzer
from reasoning.hazard_prioritizer import HazardPrioritizer
from reasoning.scene_builder import SceneBuilder
from reasoning.free_space_analyzer import FreeSpaceAnalyzer
from reasoning.path_obstacle_analyzer import PathObstacleAnalyzer

from audio.warning_generator import WarningGenerator
from audio.alert_manager import AlertManager
from audio.tts_engine import TTSEngine
from audio.speech_worker import SpeechWorker


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FRAME_WIDTH = 640
FRAME_HEIGHT = 640

SAMPLE_INTERVAL = 2

YOLO_MODEL = "yolov8n.pt"

STAIR_MODEL = (
    "runs/detect/runs/stair/"
    "yolov8n_stairs/weights/best.pt"
)

CONFIDENCE_THRESHOLD = 0.35
STAIR_CONFIDENCE_THRESHOLD = 0.40

SURFACE_MODEL = None
SURFACE_CONFIDENCE_THRESHOLD = 0.28
SURFACE_IMAGE_SIZE = 640

CAMERA_HEIGHT_FT = 3.5
CAMERA_PITCH_DEG = 16.0
HORIZONTAL_FOV_DEG = 65.0

IMAGE_SIZE = 640
WEBCAM_IMAGE_SIZE = 320

ALERT_COOLDOWN = 4.0

OBSTACLE_MARGIN = 8
NEAR_PATH_MARGIN = 40


# --------------------------------------------------
# VIDEO SOURCE PARSER
# --------------------------------------------------

def parse_video_source(source):

    if source.isdigit():
        return int(source)

    return source


# --------------------------------------------------
# DRAW TRACKED OBJECTS
# --------------------------------------------------

def draw_tracked_objects(frame, tracked_objects):

    for obj in tracked_objects:

        x1, y1, x2, y2 = map(
            int,
            obj["bbox"]
        )

        label = obj["label"]

        track_id = obj.get("track_id")
        distance_ft = obj.get("distance_ft")
        dist_suffix = f" | {distance_ft:.1f} ft" if distance_ft is not None else ""

        if track_id is not None:
            display_label = f"{label} ID:{track_id}{dist_suffix}"
        else:
            display_label = f"{label}{dist_suffix}"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 180, 0),
            2
        )

        cv2.putText(
            frame,
            display_label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 180, 0),
            2
        )

    return frame


# --------------------------------------------------
# DRAW HAZARD INFORMATION
# --------------------------------------------------

def draw_hazard_information(frame, hazard_objects):

    for obj in hazard_objects:

        x1, y1, x2, y2 = map(
            int,
            obj["bbox"]
        )

        priority = obj.get("priority", "low")
        score = obj.get("hazard_score", 0)

        if priority == "high":
            color = (0, 0, 255)

        elif priority == "medium":
            color = (0, 165, 255)

        else:
            color = (0, 255, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        text = f"{priority.upper()} | {score:.1f}"

        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 25, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return frame


# --------------------------------------------------
# DRAW STAIR DETECTIONS
# --------------------------------------------------

def draw_stair_detections(frame, stair_detections):

    for detection in stair_detections:

        x1, y1, x2, y2 = map(
            int,
            detection["bbox"]
        )

        label = detection["label"]
        confidence = detection["confidence"]

        if label == "upstair":
            display_label = "POSSIBLE ASCENDING STAIRS"
        elif label == "downstair":
            display_label = "POSSIBLE DESCENDING STAIRS"
        else:
            display_label = "POSSIBLE STAIRS"

        distance_ft = detection.get("distance_ft")
        dist_suffix = f" | {distance_ft:.1f} ft" if distance_ft is not None else ""

        color = (0, 140, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        text = f"{display_label}: {confidence:.2f}{dist_suffix}"

        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return frame


# --------------------------------------------------
# DRAW SURFACE HAZARD DETECTIONS
# --------------------------------------------------

def draw_surface_hazards(frame, detections):
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["bbox"])
        label = detection["label"]
        confidence = detection["confidence"]
        distance_ft = detection.get("distance_ft")
        dist_suffix = f" | {distance_ft:.1f} ft" if distance_ft is not None else ""

        color = (0, 0, 255) if label == "pothole" else (0, 165, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        text = f"POSSIBLE {label.upper()}: {confidence:.2f}{dist_suffix}"
        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return frame


def draw_structure_detections(frame, structure_data):
    if not structure_data:
        return frame

    # Draw walls
    for wall in structure_data.get("walls", []):
        x1, y1, x2, y2 = map(int, wall["bbox"])
        is_blocking = wall.get("is_blocking", False)
        color = (220, 0, 220) if is_blocking else (170, 80, 170)
        thickness = 3 if is_blocking else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        role_text = "WALL AHEAD" if is_blocking else "WALL"
        dist_ft = wall.get("distance_ft")
        dist_suffix = f" | {dist_ft:.1f} ft" if dist_ft is not None else ""
        cv2.putText(
            frame,
            f"{role_text}{dist_suffix}",
            (x1 + 4, max(y1 + 20, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    # Draw corners
    for corner in structure_data.get("corners", []):
        x1, y1, x2, y2 = map(int, corner["bbox"])
        cx, cy = map(int, corner["point"])
        color = (0, 255, 180)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (cx, cy), 6, color, -1)
        dist_ft = corner.get("distance_ft")
        dist_suffix = f" | {dist_ft:.1f} ft" if dist_ft is not None else ""
        ctype = corner.get("corner_type", "corner").replace("_", " ").upper()
        cv2.putText(
            frame,
            f"{ctype}{dist_suffix}",
            (max(5, x1), max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Draw turns / dead ends
    for turn in structure_data.get("turns", []):
        x1, y1, x2, y2 = map(int, turn["bbox"])
        color = (0, 220, 255) if turn["label"] != "dead_end" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        dist_ft = turn.get("distance_ft")
        dist_suffix = f" | {dist_ft:.1f} ft" if dist_ft is not None else ""
        cv2.putText(
            frame,
            f"{turn['label'].replace('_', ' ').upper()}{dist_suffix}",
            (max(5, x1 + 4), max(y1 + 22, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return frame


# --------------------------------------------------
# SURFACE HAZARD AUDIO WARNINGS
# --------------------------------------------------

def announce_surface_hazards(
    detections,
    speech_worker,
    warning_generator,
    timestamp,
    last_surface_alert
):
    for detection in detections:
        label = detection["label"]
        if label not in ("pothole", "crack"):
            continue

        previous_time = last_surface_alert.get(label, -999)
        if timestamp - previous_time >= ALERT_COOLDOWN:
            message = warning_generator.generate_surface_warning(detection)
            speech_worker.announce(message)
            last_surface_alert[label] = timestamp


# --------------------------------------------------
# DRAW CORRIDOR
# --------------------------------------------------

def draw_corridor(frame, corridor):

    if corridor is None:
        return frame

    height = frame.shape[0]

    left = corridor["left"]
    right = corridor["right"]
    center = corridor["center"]

    corridor_top = int(height * 0.65)

    cv2.line(
        frame,
        (left, height - 1),
        (left, corridor_top),
        (255, 0, 0),
        2
    )

    cv2.line(
        frame,
        (right, height - 1),
        (right, corridor_top),
        (255, 0, 0),
        2
    )

    cv2.line(
        frame,
        (center, height - 1),
        (center, corridor_top),
        (0, 0, 255),
        2
    )

    return frame


# --------------------------------------------------
# DRAW MASK OVERLAY
# --------------------------------------------------

def draw_mask_overlay(
    frame,
    mask,
    color,
    alpha=0.25
):

    overlay = frame.copy()

    overlay[mask == 1] = color

    return cv2.addWeighted(
        frame,
        1 - alpha,
        overlay,
        alpha,
        0
    )


# --------------------------------------------------
# DRAW PATH RELATIONSHIPS
# --------------------------------------------------

def draw_path_relationships(
    frame,
    path_obstacle_data
):

    for obj in path_obstacle_data:

        x1, y1, x2, y2 = map(
            int,
            obj["bbox"]
        )

        relation = obj["path_relation"]

        if relation == "blocking":
            color = (0, 0, 255)

        elif relation == "near_path":
            color = (0, 165, 255)

        elif relation == "outside_path":
            color = (0, 255, 0)

        else:
            color = (255, 255, 255)

        cv2.putText(
            frame,
            relation.upper(),
            (x1, min(y2 + 20, frame.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return frame


# --------------------------------------------------
# STAIR AUDIO WARNING
# --------------------------------------------------

def announce_stair_warnings(
    stair_detections,
    speech_worker,
    warning_generator,
    timestamp,
    last_stair_alert
):

    for detection in stair_detections:

        label = detection["label"]

        if label not in ("upstair", "downstair"):
            continue

        previous_time = last_stair_alert.get(label, -999)

        if timestamp - previous_time >= ALERT_COOLDOWN:

            message = warning_generator.generate_stair_warning(detection)
            speech_worker.announce(message)

            last_stair_alert[label] = timestamp


# --------------------------------------------------
# STRUCTURE AUDIO WARNING (WALLS, TURNS, CORNERS)
# --------------------------------------------------

def announce_structure_warnings(
    structure_data,
    speech_worker,
    warning_generator,
    timestamp,
    last_structure_alert
):
    if not structure_data:
        return

    # Prioritize turns / dead ends, then blocking/close walls, then corners.
    candidates = []

    for turn in structure_data.get("turns", []):
        if turn.get("distance_ft", 99.0) <= 18.0:
            candidates.append((turn["label"], turn))

    for wall in structure_data.get("walls", []):
        dist = wall.get("distance_ft", 99.0)
        if (wall.get("is_blocking") and dist <= 12.0) or dist <= 4.5:
            key = "wall_ahead" if wall.get("is_blocking") else f"wall_{wall.get('horizontal_position')}"
            candidates.append((key, wall))

    for corner in structure_data.get("corners", []):
        if corner.get("distance_ft", 99.0) <= 14.0:
            candidates.append((corner.get("corner_type", "corner"), corner))

    for alert_key, item in candidates:
        previous_time = last_structure_alert.get(alert_key, -999)
        if timestamp - previous_time >= ALERT_COOLDOWN:
            message = warning_generator.generate_structure_warning(item)
            if message:
                speech_worker.announce(message)
                last_structure_alert[alert_key] = timestamp
                break


def announce_traffic_light_states(traffic_data, speech_worker, last_states):
    """Speak confirmed traffic-light colors once per state change."""
    lights = traffic_data.get("traffic_lights", []) if traffic_data else []
    active_ids = set()
    for light in lights:
        track_id = light.get("track_id")
        key = track_id if track_id is not None else tuple(light.get("bbox", ()))
        active_ids.add(key)
        state = light.get("state", "unknown")
        if state not in ("red", "yellow", "green"):
            continue
        if last_states.get(key) != state:
            speech_worker.announce(f"Traffic light is {state}.")
            last_states[key] = state
    for key in list(last_states):
        if key not in active_ids:
            del last_states[key]


# --------------------------------------------------
# REAL-TIME PERCEPTION & RENDERING HELPERS
# --------------------------------------------------

def run_perception_pipeline(
    frame_rgb,
    frame_bgr,
    timestamp,
    object_tracker,
    path_segmenter,
    stair_detector,
    surface_hazard_detector,
    structure_analyzer,
    free_space_analyzer,
    path_obstacle_analyzer,
    spatial_analyzer,
    motion_analyzer,
    scene_builder,
    hazard_prioritizer,
    warning_generator,
    alert_manager,
    speech_worker,
    last_stair_alert,
    last_surface_alert,
    last_structure_alert,
    traffic_analyzer=None,
    last_traffic_states=None,
    original_shape=None,
    frame_captured_at=None
):
    tracked_objects = object_tracker.track(frame_rgb)
    path_data = path_segmenter.segment(frame_rgb)
    traffic_data = (
        traffic_analyzer.analyze(
            frame_bgr,
            tracked_objects,
            walkable_mask=path_data["walkable_mask"],
            original_shape=original_shape,
        )
        if traffic_analyzer is not None
        else {"traffic_lights": [], "crosswalk": None}
    )
    stair_detections = stair_detector.detect(
        frame_bgr,
        original_shape=original_shape
    )

    free_space_data = free_space_analyzer.analyze(
        walkable_mask=path_data["walkable_mask"],
        tracked_objects=tracked_objects
    )

    surface_hazards = surface_hazard_detector.detect(
        frame_bgr,
        walkable_mask=path_data["walkable_mask"],
        corridor=free_space_data["corridor"],
        original_shape=original_shape
    )

    structure_data = structure_analyzer.analyze(
        walkable_mask=path_data["walkable_mask"],
        wall_mask=path_data["wall_mask"],
        frame_shape=frame_rgb.shape,
        free_space_mask=free_space_data["free_space_mask"],
        frame_bgr=frame_bgr,
        original_shape=original_shape
    )

    path_obstacle_data = path_obstacle_analyzer.analyze(
        tracked_objects=tracked_objects,
        corridor=free_space_data["corridor"]
    )

    spatial_objects = spatial_analyzer.analyze(
        tracked_objects,
        frame_rgb.shape,
        original_shape=original_shape
    )

    motion_objects = motion_analyzer.analyze(
        spatial_objects,
        timestamp
    )

    scene = scene_builder.build(
        timestamp=timestamp,
        objects=motion_objects,
        frame_shape=frame_rgb.shape,
        walkable_area=path_data["walkable_mask"],
        walkable_area_ratio=path_data["walkable_area_ratio"],
        corridor=free_space_data["corridor"],
        path_direction=free_space_data["direction"],
        walls=structure_data["walls"],
        turns=structure_data["turns"],
        corners=structure_data["corners"]
    )

    scene["free_space_mask"] = free_space_data["free_space_mask"]
    scene["free_space_ratio"] = free_space_data["free_space_ratio"]
    scene["path_obstacles"] = path_obstacle_data
    scene["stair_detections"] = stair_detections
    scene["surface_hazards"] = surface_hazards
    scene["structure"] = structure_data

    hazard_objects = hazard_prioritizer.analyze(
        scene["objects"],
        frame_rgb.shape,
        timestamp
    )
    scene["hazards"] = hazard_objects

    active_track_ids = {
        obj["track_id"]
        for obj in scene["hazards"]
        if obj.get("track_id") is not None
    }
    alert_manager.prune_missing(active_track_ids)

    previous_target_id = speech_worker.active_target_id
    if (
        previous_target_id is not None
        and previous_target_id not in active_track_ids
    ):
        # Stop an alert as soon as its tracked object disappears.
        speech_worker.cancel(target_id=previous_target_id)
        previous_target_id = None

    # A slow inference result must never start a new spoken alert after its
    # source frame has fallen behind the live camera/video.
    alerts_current = (
        frame_captured_at is None
        or time.perf_counter() - frame_captured_at <= 1.0
    )
    if not alerts_current:
        speech_worker.cancel()

    if alerts_current and scene["hazards"]:
        # Focus on the nearest-proximity obstacle in the current frame.
        nearest_hazard = max(
            scene["hazards"],
            key=lambda h: (
                h.get("proximity_score", 0.0),
                h.get("relative_size", 0.0),
                h.get("hazard_score", 0.0)
            )
        )
        nearest_hazard["distance_label"] = warning_generator.classify_distance(
            nearest_hazard
        )
        nearest_id = nearest_hazard.get("track_id")
        is_new_focus = nearest_id != previous_target_id

        warning = warning_generator.generate(
            nearest_hazard,
            allow_low=True
        )
        if warning is not None:
            should_speak = alert_manager.should_announce(
                nearest_hazard,
                timestamp,
                force=is_new_focus
            )
            if should_speak:
                speech_worker.announce(
                    warning,
                    target_id=nearest_id,
                    interrupt=False
                )

    if alerts_current:
        announce_stair_warnings(
            stair_detections=scene["stair_detections"],
            speech_worker=speech_worker,
            warning_generator=warning_generator,
            timestamp=timestamp,
            last_stair_alert=last_stair_alert
        )

        announce_surface_hazards(
            detections=scene["surface_hazards"],
            speech_worker=speech_worker,
            warning_generator=warning_generator,
            timestamp=timestamp,
            last_surface_alert=last_surface_alert
        )

        announce_structure_warnings(
            structure_data=structure_data,
            speech_worker=speech_worker,
            warning_generator=warning_generator,
            timestamp=timestamp,
            last_structure_alert=last_structure_alert
        )
        announce_traffic_light_states(
            traffic_data,
            speech_worker,
            last_traffic_states if last_traffic_states is not None else {},
        )

    return {
        "tracked_objects": tracked_objects,
        "path_data": path_data,
        "free_space_data": free_space_data,
        "path_obstacle_data": path_obstacle_data,
        "stair_detections": stair_detections,
        "surface_hazards": surface_hazards,
        "structure_data": structure_data,
        "traffic_data": traffic_data,
        "scene": scene
    }


def render_display_frame(display_frame, results):
    if results is None:
        return display_frame

    path_data = results["path_data"]
    free_space_data = results["free_space_data"]
    tracked_objects = results["tracked_objects"]
    path_obstacle_data = results["path_obstacle_data"]
    stair_detections = results["stair_detections"]
    surface_hazards = results["surface_hazards"]
    structure_data = results.get("structure_data", {})
    scene = results["scene"]

    display_frame = draw_mask_overlay(
        display_frame,
        path_data["walkable_mask"],
        (0, 200, 0),
        alpha=0.25
    )

    if "wall_mask" in path_data:
        display_frame = draw_mask_overlay(
            display_frame,
            path_data["wall_mask"],
            (180, 0, 180),
            alpha=0.18
        )

    display_frame = draw_mask_overlay(
        display_frame,
        free_space_data["free_space_mask"],
        (255, 255, 0),
        alpha=0.15
    )

    display_frame = draw_corridor(
        display_frame,
        free_space_data["corridor"]
    )

    display_frame = draw_structure_detections(
        display_frame,
        structure_data
    )

    display_frame = draw_tracked_objects(
        display_frame,
        scene["objects"]
    )

    display_frame = draw_path_relationships(
        display_frame,
        path_obstacle_data
    )

    display_frame = draw_hazard_information(
        display_frame,
        scene["hazards"]
    )

    display_frame = draw_stair_detections(
        display_frame,
        scene["stair_detections"]
    )

    display_frame = draw_surface_hazards(
        display_frame,
        scene["surface_hazards"]
    )

    path_direction = path_data["path_direction"]
    free_direction = free_space_data["direction"]
    walkable_ratio = path_data["walkable_area_ratio"]
    free_ratio = free_space_data["free_space_ratio"]

    walls = structure_data.get("walls", [])
    corners = structure_data.get("corners", [])
    turns = structure_data.get("turns", [])
    turn_text = turns[0]["label"].replace("_", " ") if turns else "none"

    all_distances = [
        item["distance_ft"]
        for item in (
            scene["hazards"]
            + surface_hazards
            + stair_detections
            + walls
            + corners
            + turns
        )
        if item.get("distance_ft") is not None
    ]
    nearest_dist_text = f"{min(all_distances):.1f} ft" if all_distances else "N/A"

    cv2.putText(
        display_frame,
        f"Walkable direction: {path_direction}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Free-space direction: {free_direction}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Walkable ratio: {walkable_ratio:.2f}",
        (15, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Free-space ratio: {free_ratio:.2f}",
        (15, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Stairs: {len(stair_detections)} | Surface: {len(surface_hazards)}",
        (15, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 165, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Walls: {len(walls)} | Corners: {len(corners)} | Turn: {turn_text}",
        (15, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 120, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Nearest obstacle: {nearest_dist_text}",
        (15, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )

    return display_frame


class PerceptionWorker:
    """Runs perception and reasoning on the latest frame asynchronously."""

    def __init__(self, pipeline_kwargs):
        self.pipeline_kwargs = pipeline_kwargs
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._pending_frame = None
        self._latest_results = None
        self._latest_result_time = 0.0
        self._running = True
        self._thread = threading.Thread(
            target=self._run,
            daemon=True
        )
        self._thread.start()

    def submit(self, frame_rgb, frame_bgr, timestamp, original_shape=None):
        with self._lock:
            self._pending_frame = (
                frame_rgb, frame_bgr, timestamp, original_shape,
                time.perf_counter()
            )
        self._new_frame_event.set()

    def get_latest_results(self):
        with self._lock:
            if (
                self._latest_results is not None
                and time.perf_counter() - self._latest_result_time > 1.0
            ):
                return None
            return self._latest_results

    def _run(self):
        while self._running:
            if not self._new_frame_event.wait(timeout=0.2):
                continue

            with self._lock:
                item = self._pending_frame
                self._pending_frame = None
                self._new_frame_event.clear()

            if item is None:
                continue

            frame_rgb, frame_bgr, timestamp, original_shape, captured_at = item
            results = run_perception_pipeline(
                frame_rgb=frame_rgb,
                frame_bgr=frame_bgr,
                timestamp=timestamp,
                original_shape=original_shape,
                frame_captured_at=captured_at,
                **self.pipeline_kwargs
            )

            with self._lock:
                self._latest_results = results
                self._latest_result_time = captured_at

    def stop(self):
        self._running = False
        self._new_frame_event.set()
        self._thread.join(timeout=2.0)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    # ----------------------------------------------
    # VIDEO SOURCE
    # ----------------------------------------------

    if len(sys.argv) > 1:
        source = parse_video_source(sys.argv[1])
    else:
        source = 0

    is_webcam = isinstance(source, int)

    video = VideoInput(source)

    print("\nInitializing PathSense...")

    # ----------------------------------------------
    # FRAME PROCESSOR
    # ----------------------------------------------

    frame_processor = FrameProcessor(
        target_width=FRAME_WIDTH,
        target_height=FRAME_HEIGHT,
        sample_interval=1
    )

    # ----------------------------------------------
    # OBJECT TRACKER
    # ----------------------------------------------

    object_tracker = ObjectTracker(
        model_path=YOLO_MODEL,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        image_size=WEBCAM_IMAGE_SIZE
    )

    # ----------------------------------------------
    # PATH SEGMENTER
    # ----------------------------------------------

    path_segmenter = PathSegmenter(
        device="cpu"
    )

    # ----------------------------------------------
    # DEPTH & STRUCTURE ESTIMATION
    # ----------------------------------------------

    depth_estimator = DepthEstimator(
        camera_height_ft=CAMERA_HEIGHT_FT,
        camera_pitch_deg=CAMERA_PITCH_DEG,
        horizontal_fov_deg=HORIZONTAL_FOV_DEG
    )
    traffic_analyzer = TrafficAnalyzer(depth_estimator=depth_estimator)

    structure_analyzer = StructureAnalyzer(
        depth_estimator=depth_estimator,
        min_confirm_frames=2
    )

    # ----------------------------------------------
    # STAIR DETECTOR
    # ----------------------------------------------

    stair_detector = StairDetector(
        model_path=STAIR_MODEL,
        confidence_threshold=STAIR_CONFIDENCE_THRESHOLD,
        device="cpu",
        depth_estimator=depth_estimator
    )

    # ----------------------------------------------
    # SURFACE HAZARD DETECTOR
    # ----------------------------------------------

    surface_hazard_detector = SurfaceHazardDetector(
        model_path=SURFACE_MODEL,
        confidence_threshold=SURFACE_CONFIDENCE_THRESHOLD,
        image_size=SURFACE_IMAGE_SIZE,
        device="cpu",
        depth_estimator=depth_estimator
    )

    # ----------------------------------------------
    # REASONING MODULES
    # ----------------------------------------------

    spatial_analyzer = SpatialAnalyzer(
        depth_estimator=depth_estimator
    )

    motion_analyzer = MotionAnalyzer()

    hazard_prioritizer = HazardPrioritizer()

    scene_builder = SceneBuilder()

    # ----------------------------------------------
    # FREE-SPACE ANALYZER
    # ----------------------------------------------

    free_space_analyzer = FreeSpaceAnalyzer(
        obstacle_margin=OBSTACLE_MARGIN,
        history_size=5,
        max_missing_frames=3
    )

    # ----------------------------------------------
    # PATH-OBSTACLE ANALYZER
    # ----------------------------------------------

    path_obstacle_analyzer = PathObstacleAnalyzer(
        near_path_margin=NEAR_PATH_MARGIN
    )

    # ----------------------------------------------
    # AUDIO MODULES
    # ----------------------------------------------

    warning_generator = WarningGenerator()

    alert_manager = AlertManager(
        cooldown_seconds=ALERT_COOLDOWN
    )

    tts_engine = TTSEngine()

    speech_worker = SpeechWorker(
        tts_engine
    )

    # Separate cooldown tracking for stair, surface, and structural warnings.
    last_stair_alert = {}
    last_surface_alert = {}
    last_structure_alert = {}
    last_traffic_states = {}

    # Start webcam timing after model initialization.
    webcam_start = time.perf_counter()

    print("\nPathSense initialized successfully.")
    print("Stair detection enabled.")
    print("Surface hazard detection enabled.")
    print("Wall, turn, and corner detection enabled.")
    print("Distance estimation (feet) enabled.")
    print("Press Q to exit.\n")

    pipeline_kwargs = {
        "object_tracker": object_tracker,
        "path_segmenter": path_segmenter,
        "stair_detector": stair_detector,
        "surface_hazard_detector": surface_hazard_detector,
        "structure_analyzer": structure_analyzer,
        "free_space_analyzer": free_space_analyzer,
        "path_obstacle_analyzer": path_obstacle_analyzer,
        "spatial_analyzer": spatial_analyzer,
        "motion_analyzer": motion_analyzer,
        "scene_builder": scene_builder,
        "hazard_prioritizer": hazard_prioritizer,
        "warning_generator": warning_generator,
        "alert_manager": alert_manager,
        "speech_worker": speech_worker,
        "last_stair_alert": last_stair_alert,
        "last_surface_alert": last_surface_alert,
        "last_structure_alert": last_structure_alert,
        "traffic_analyzer": traffic_analyzer,
        "last_traffic_states": last_traffic_states,
    }

    perception_worker = PerceptionWorker(pipeline_kwargs)

    video_fps = 30.0
    if not is_webcam:
        fps = video.capture.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            video_fps = fps
    playback_start = time.perf_counter()

    # ----------------------------------------------
    # MAIN PROCESSING LOOP
    # ----------------------------------------------

    try:

        while True:

            # --------------------------------------
            # READ FRAME
            # --------------------------------------

            frame, frame_id, timestamp = video.read()

            if frame is None:

                print("Video stream ended.")
                speech_worker.cancel()
                break

            if is_webcam:

                timestamp = (
                    time.perf_counter() - webcam_start
                )
            elif timestamp <= 0 and frame_id > 1:
                timestamp = (frame_id - 1) / video_fps

            # --------------------------------------
            # FRAME PROCESSING
            # --------------------------------------

            processed_data = frame_processor.process(
                frame,
                frame_id,
                timestamp
            )

            frame_rgb = processed_data["frame"]
            frame_bgr = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR
            )

            timestamp = processed_data["timestamp"]
            original_shape = processed_data.get("original_shape")

            if not is_webcam and frame_id == 1:
                # Prime initial detections on frame 1 and align playback clock.
                results = run_perception_pipeline(
                    frame_rgb=frame_rgb,
                    frame_bgr=frame_bgr,
                    timestamp=timestamp,
                    original_shape=original_shape,
                    frame_captured_at=time.perf_counter(),
                    **pipeline_kwargs
                )
                with perception_worker._lock:
                    perception_worker._latest_results = results
                playback_start = time.perf_counter() - timestamp
            else:
                # Non-blocking: submit latest frame and render with most recent results.
                perception_worker.submit(
                    frame_rgb,
                    frame_bgr,
                    timestamp,
                    original_shape=original_shape
                )
                results = perception_worker.get_latest_results()

            display_frame = render_display_frame(
                frame_bgr.copy(),
                results
            )

            # --------------------------------------
            # DISPLAY OUTPUT
            # --------------------------------------

            cv2.imshow(
                "PathSense",
                display_frame
            )

            if is_webcam:
                wait_ms = 1
            else:
                target_time = playback_start + timestamp
                wait_ms = max(1, int((target_time - time.perf_counter()) * 1000))

            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:

        print("\nPathSense interrupted by user.")

    finally:

        # ------------------------------------------
        # SHUTDOWN
        # ------------------------------------------

        print("\nShutting down PathSense...")

        if perception_worker is not None:
            perception_worker.stop()

        speech_worker.stop()

        video.release()

        cv2.destroyAllWindows()

        print("PathSense shutdown complete.")


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
