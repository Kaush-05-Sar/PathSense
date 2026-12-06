
import cv2
import sys
import time

# --------------------------------------------------
# MODULE IMPORTS
# --------------------------------------------------

from input.camera_input import VideoInput
from input.frame_processor import FrameProcessor

from perception.object_tracker import ObjectTracker
from perception.path_segmenter import PathSegmenter
from perception.stair_detector import StairDetector
from perception.surface_hazard_detector import SurfaceHazardDetector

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

SURFACE_MODEL = (
    "runs/detect/surface_hazards/"
    "yolov8n_pothole_crack/weights/best.pt"
)
SURFACE_CONFIDENCE_THRESHOLD = 0.35

IMAGE_SIZE = 640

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

        if track_id is not None:
            display_label = f"{label} ID:{track_id}"
        else:
            display_label = label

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

        color = (0, 140, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        text = f"{display_label}: {confidence:.2f}"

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

        color = (0, 0, 255) if label == "pothole" else (0, 165, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        text = f"POSSIBLE {label.upper()}: {confidence:.2f}"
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
# SURFACE HAZARD AUDIO WARNINGS
# --------------------------------------------------

def announce_surface_hazards(
    detections,
    speech_worker,
    timestamp,
    last_surface_alert
):
    messages = {
        "pothole": "Caution. Possible pothole detected.",
        "crack": "Caution. Possible road crack detected."
    }

    for detection in detections:
        label = detection["label"]

        if label not in messages:
            continue

        previous_time = last_surface_alert.get(label, -999)

        if timestamp - previous_time >= ALERT_COOLDOWN:
            speech_worker.announce(messages[label])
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
    timestamp,
    last_stair_alert
):

    messages = {
        "upstair": "Caution. Possible ascending stairs detected.",
        "downstair": "Warning. Possible descending stairs detected."
    }

    for detection in stair_detections:

        label = detection["label"]

        if label not in messages:
            continue

        previous_time = last_stair_alert.get(label, -999)

        if timestamp - previous_time >= ALERT_COOLDOWN:

            speech_worker.announce(
                messages[label]
            )

            last_stair_alert[label] = timestamp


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

    video = VideoInput(source)

    print("\nInitializing PathSense...")

    # ----------------------------------------------
    # FRAME PROCESSOR
    # ----------------------------------------------

    frame_processor = FrameProcessor(
        target_width=FRAME_WIDTH,
        target_height=FRAME_HEIGHT,
        sample_interval=SAMPLE_INTERVAL
    )

    # ----------------------------------------------
    # OBJECT TRACKER
    # ----------------------------------------------

    object_tracker = ObjectTracker(
        model_path=YOLO_MODEL,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        image_size=IMAGE_SIZE
    )

    # ----------------------------------------------
    # PATH SEGMENTER
    # ----------------------------------------------

    path_segmenter = PathSegmenter(
        device="cpu"
    )

    # ----------------------------------------------
    # STAIR DETECTOR
    # ----------------------------------------------

    stair_detector = StairDetector(
        model_path=STAIR_MODEL,
        confidence_threshold=STAIR_CONFIDENCE_THRESHOLD,
        device="cpu"
    )

    # ----------------------------------------------
    # SURFACE HAZARD DETECTOR
    # ----------------------------------------------

    surface_hazard_detector = SurfaceHazardDetector(
        model_path=SURFACE_MODEL,
        confidence_threshold=SURFACE_CONFIDENCE_THRESHOLD,
        device="cpu"
    )

    # ----------------------------------------------
    # REASONING MODULES
    # ----------------------------------------------

    spatial_analyzer = SpatialAnalyzer()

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

    # Separate cooldown tracking for stair warnings.
    last_stair_alert = {}
    last_surface_alert = {}

    # Start webcam timing after model initialization.
    webcam_start = time.perf_counter()

    print("\nPathSense initialized successfully.")
    print("Stair detection enabled.")
    print("Surface hazard detection enabled (experimental).")
    print("Press Q to exit.\n")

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
                break

            if isinstance(source, int):

                timestamp = (
                    time.perf_counter() - webcam_start
                )

            # --------------------------------------
            # FRAME PROCESSING
            # --------------------------------------

            processed_data = frame_processor.process(
                frame,
                frame_id,
                timestamp
            )

            if processed_data is None:

                cv2.imshow(
                    "PathSense",
                    frame.copy()
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                continue

            frame_rgb = processed_data["frame"]

            timestamp = processed_data["timestamp"]

            # --------------------------------------
            # OBJECT TRACKING
            # --------------------------------------

            tracked_objects = object_tracker.track(
                frame_rgb
            )

            # --------------------------------------
            # WALKABLE AREA SEGMENTATION
            # --------------------------------------

            path_data = path_segmenter.segment(
                frame_rgb
            )

            # --------------------------------------
            # STAIR DETECTION
            # --------------------------------------

            stair_detections = stair_detector.detect(
                frame_rgb
            )

            # --------------------------------------
            # SURFACE HAZARD DETECTION
            # --------------------------------------

            surface_hazards = surface_hazard_detector.detect(
                frame_rgb
            )

            # --------------------------------------
            # FREE-SPACE ANALYSIS
            # --------------------------------------

            free_space_data = free_space_analyzer.analyze(
                walkable_mask=path_data["walkable_mask"],
                tracked_objects=tracked_objects
            )

            # --------------------------------------
            # PATH-OBSTACLE ANALYSIS
            # --------------------------------------

            path_obstacle_data = path_obstacle_analyzer.analyze(
                tracked_objects=tracked_objects,
                corridor=free_space_data["corridor"]
            )

            # --------------------------------------
            # SPATIAL ANALYSIS
            # --------------------------------------

            spatial_objects = spatial_analyzer.analyze(
                tracked_objects,
                frame_rgb.shape
            )

            # --------------------------------------
            # MOTION ANALYSIS
            # --------------------------------------

            motion_objects = motion_analyzer.analyze(
                spatial_objects,
                timestamp
            )

            # --------------------------------------
            # SCENE BUILDING
            # --------------------------------------

            scene = scene_builder.build(

                timestamp=timestamp,

                objects=motion_objects,

                frame_shape=frame_rgb.shape,

                walkable_area=path_data["walkable_mask"],

                walkable_area_ratio=path_data[
                    "walkable_area_ratio"
                ],

                corridor=free_space_data["corridor"],

                path_direction=free_space_data["direction"]

            )

            # Store free-space information.
            scene["free_space_mask"] = (
                free_space_data["free_space_mask"]
            )

            scene["free_space_ratio"] = (
                free_space_data["free_space_ratio"]
            )

            # Store object-path relationships.
            scene["path_obstacles"] = path_obstacle_data

            # Store stair detections.
            scene["stair_detections"] = stair_detections
            scene["surface_hazards"] = surface_hazards

            # --------------------------------------
            # HAZARD PRIORITIZATION
            # --------------------------------------

            hazard_objects = hazard_prioritizer.analyze(

                scene["objects"],

                frame_rgb.shape,

                timestamp

            )

            scene["hazards"] = hazard_objects

            # --------------------------------------
            # EXISTING OBJECT AUDIO WARNINGS
            # --------------------------------------

            for hazard in scene["hazards"]:

                warning = warning_generator.generate(
                    hazard
                )

                if warning is None:
                    continue

                should_announce = alert_manager.should_announce(
                    hazard,
                    timestamp
                )

                if should_announce:

                    speech_worker.announce(
                        warning
                    )

            # --------------------------------------
            # STAIR AUDIO WARNINGS
            # --------------------------------------

            announce_stair_warnings(
                stair_detections=scene["stair_detections"],
                speech_worker=speech_worker,
                timestamp=timestamp,
                last_stair_alert=last_stair_alert
            )

            # --------------------------------------
            # SURFACE HAZARD AUDIO WARNINGS
            # --------------------------------------

            announce_surface_hazards(
                detections=scene["surface_hazards"],
                speech_worker=speech_worker,
                timestamp=timestamp,
                last_surface_alert=last_surface_alert
            )

            # --------------------------------------
            # PREPARE DISPLAY FRAME
            # --------------------------------------

            display_frame = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR
            )

            # --------------------------------------
            # WALKABLE AREA OVERLAY
            # --------------------------------------

            display_frame = draw_mask_overlay(
                display_frame,
                path_data["walkable_mask"],
                (0, 200, 0),
                alpha=0.25
            )

            # --------------------------------------
            # FREE-SPACE OVERLAY
            # --------------------------------------

            display_frame = draw_mask_overlay(
                display_frame,
                free_space_data["free_space_mask"],
                (255, 255, 0),
                alpha=0.15
            )

            # --------------------------------------
            # DRAW FREE-SPACE CORRIDOR
            # --------------------------------------

            display_frame = draw_corridor(
                display_frame,
                free_space_data["corridor"]
            )

            # --------------------------------------
            # DRAW TRACKED OBJECTS
            # --------------------------------------

            display_frame = draw_tracked_objects(
                display_frame,
                tracked_objects
            )

            # --------------------------------------
            # DRAW PATH RELATIONSHIPS
            # --------------------------------------

            display_frame = draw_path_relationships(
                display_frame,
                path_obstacle_data
            )

            # --------------------------------------
            # DRAW PRIORITIZED HAZARDS
            # --------------------------------------

            display_frame = draw_hazard_information(
                display_frame,
                scene["hazards"]
            )

            # --------------------------------------
            # DRAW STAIR DETECTIONS
            # --------------------------------------

            display_frame = draw_stair_detections(
                display_frame,
                scene["stair_detections"]
            )

            # --------------------------------------
            # DRAW SURFACE HAZARD DETECTIONS
            # --------------------------------------

            display_frame = draw_surface_hazards(
                display_frame,
                scene["surface_hazards"]
            )

            # --------------------------------------
            # DISPLAY PATH INFORMATION
            # --------------------------------------

            path_direction = path_data["path_direction"]

            free_direction = free_space_data["direction"]

            walkable_ratio = path_data["walkable_area_ratio"]

            free_ratio = free_space_data["free_space_ratio"]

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
                f"Stairs detected: {len(stair_detections)}",
                (15, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"Surface hazards: {len(surface_hazards)}",
                (15, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2
            )

            # --------------------------------------
            # DISPLAY OUTPUT
            # --------------------------------------

            cv2.imshow(
                "PathSense",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:

        print("\nPathSense interrupted by user.")

    finally:

        # ------------------------------------------
        # SHUTDOWN
        # ------------------------------------------

        print("\nShutting down PathSense...")

        speech_worker.stop()

        video.release()

        cv2.destroyAllWindows()

        print("PathSense shutdown complete.")


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
