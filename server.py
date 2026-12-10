import asyncio
import datetime
import ipaddress
import os
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import app as pathsense_app
from perception.depth_estimator import DepthEstimator
from perception.object_tracker import ObjectTracker
from perception.path_segmenter import PathSegmenter
from perception.stair_detector import StairDetector
from perception.structure_analyzer import StructureAnalyzer
from perception.surface_hazard_detector import SurfaceHazardDetector
from perception.traffic_analyzer import TrafficAnalyzer
from reasoning.free_space_analyzer import FreeSpaceAnalyzer
from reasoning.hazard_prioritizer import HazardPrioritizer
from reasoning.motion_analyzer import MotionAnalyzer
from reasoning.path_obstacle_analyzer import PathObstacleAnalyzer
from reasoning.scene_builder import SceneBuilder
from reasoning.spatial_analyzer import SpatialAnalyzer
from audio.alert_manager import AlertManager
from audio.warning_generator import WarningGenerator

BASE_DIR = Path(__file__).resolve().parent
MOBILE_DIR = BASE_DIR / "mobile"
CERTS_DIR = BASE_DIR / "certs"


class BrowserSpeechCollector:
    """Drop-in replacement for SpeechWorker that collects alerts for the phone."""

    def __init__(self):
        self.active_target_id = None
        self._pending_messages = []
        self._lock = threading.Lock()

    def announce(self, message, target_id=None, interrupt=False):
        if not message:
            return
        with self._lock:
            self.active_target_id = target_id
            if interrupt:
                self._pending_messages.clear()
            self._pending_messages.append(message)

    def cancel(self, target_id=None):
        with self._lock:
            if target_id is not None and self.active_target_id != target_id:
                return
            self.active_target_id = None

    def drain_messages(self):
        with self._lock:
            msgs = list(self._pending_messages)
            self._pending_messages.clear()
            return msgs


def get_lan_ip():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        return "127.0.0.1"


def _cert_has_ip(cert_path, ip_str):
    try:
        from cryptography import x509

        cert = x509.load_pem_x509_certificate(Path(cert_path).read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        ips = {str(addr) for addr in san.value.get_values_for_type(x509.IPAddress)}
        return ip_str in ips
    except Exception:
        return False


def ensure_self_signed_cert(lan_ip):
    """Create a self-signed TLS cert so mobile browsers allow camera over LAN."""
    CERTS_DIR.mkdir(exist_ok=True)
    cert_path = CERTS_DIR / "cert.pem"
    key_path = CERTS_DIR / "key.pem"

    if cert_path.exists() and key_path.exists() and _cert_has_ip(cert_path, lan_ip):
        return str(cert_path), str(key_path)

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "PathSense Local"),
    ])

    san_entries = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))
    except ValueError:
        pass

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


def build_pipeline_state():
    depth_estimator = DepthEstimator(
        camera_height_ft=getattr(pathsense_app, "CAMERA_HEIGHT_FT", 3.5),
        camera_pitch_deg=getattr(pathsense_app, "CAMERA_PITCH_DEG", 16.0),
        horizontal_fov_deg=getattr(pathsense_app, "HORIZONTAL_FOV_DEG", 65.0),
    )
    speech_collector = BrowserSpeechCollector()

    pipeline_kwargs = {
        "object_tracker": ObjectTracker(
            model_path=pathsense_app.YOLO_MODEL,
            confidence_threshold=pathsense_app.CONFIDENCE_THRESHOLD,
            image_size=pathsense_app.WEBCAM_IMAGE_SIZE,
        ),
        "path_segmenter": PathSegmenter(device="cpu", input_size=256),
        "stair_detector": StairDetector(
            model_path=pathsense_app.STAIR_MODEL,
            confidence_threshold=pathsense_app.STAIR_CONFIDENCE_THRESHOLD,
            device="cpu",
            depth_estimator=depth_estimator,
        ),
        "surface_hazard_detector": SurfaceHazardDetector(
            model_path=pathsense_app.SURFACE_MODEL,
            confidence_threshold=pathsense_app.SURFACE_CONFIDENCE_THRESHOLD,
            image_size=pathsense_app.SURFACE_IMAGE_SIZE,
            device="cpu",
            depth_estimator=depth_estimator,
        ),
        "structure_analyzer": StructureAnalyzer(
            depth_estimator=depth_estimator,
            min_confirm_frames=2,
        ),
        "free_space_analyzer": FreeSpaceAnalyzer(
            obstacle_margin=pathsense_app.OBSTACLE_MARGIN,
            history_size=5,
            max_missing_frames=3,
        ),
        "path_obstacle_analyzer": PathObstacleAnalyzer(
            near_path_margin=pathsense_app.NEAR_PATH_MARGIN
        ),
        "spatial_analyzer": SpatialAnalyzer(depth_estimator=depth_estimator),
        "motion_analyzer": MotionAnalyzer(),
        "scene_builder": SceneBuilder(),
        "hazard_prioritizer": HazardPrioritizer(),
        "warning_generator": WarningGenerator(),
        "alert_manager": AlertManager(cooldown_seconds=pathsense_app.ALERT_COOLDOWN),
        "speech_worker": speech_collector,
        "last_stair_alert": {},
        "last_surface_alert": {},
        "last_structure_alert": {},
    }
    return {
        "pipeline_kwargs": pipeline_kwargs,
        "traffic_analyzer": TrafficAnalyzer(depth_estimator=depth_estimator),
        "start_time": time.perf_counter(),
    }


def _norm_bbox(bbox, width, height):
    x1, y1, x2, y2 = bbox
    return [
        round(x1 / width, 4),
        round(y1 / height, 4),
        round(x2 / width, 4),
        round(y2 / height, 4),
    ]


def serialize_results(results, alerts, latency_ms, width, height):
    scene = results["scene"]
    free_space = results["free_space_data"]
    path_data = results["path_data"]
    traffic = results.get("traffic_data", {})
    structure = results.get("structure_data", {})

    relation_map = {
        obj.get("track_id"): obj.get("path_relation", "unknown")
        for obj in results.get("path_obstacle_data", [])
        if obj.get("track_id") is not None
    }

    hazards = [
        {
            "track_id": h.get("track_id"),
            "label": h.get("label"),
            "bbox": _norm_bbox(h["bbox"], width, height),
            "priority": h.get("priority", "low"),
            "distance_ft": h.get("distance_ft"),
            "distance_text": h.get("distance_text", ""),
            "motion": h.get("motion_status", "unknown"),
            "path_relation": relation_map.get(h.get("track_id"), "unknown"),
        }
        for h in scene.get("hazards", [])
    ]

    stairs = [
        {
            "label": s.get("label"),
            "bbox": _norm_bbox(s["bbox"], width, height),
            "distance_ft": s.get("distance_ft"),
            "distance_text": s.get("distance_text", ""),
        }
        for s in results.get("stair_detections", [])
    ]

    surface = [
        {
            "label": s.get("label"),
            "bbox": _norm_bbox(s["bbox"], width, height),
            "distance_ft": s.get("distance_ft"),
            "distance_text": s.get("distance_text", ""),
        }
        for s in results.get("surface_hazards", [])
    ]

    walls = [
        {
            "label": w.get("label", "wall"),
            "wall_role": w.get("wall_role", "side_wall"),
            "is_blocking": bool(w.get("is_blocking", False)),
            "bbox": _norm_bbox(w["bbox"], width, height),
            "distance_ft": w.get("distance_ft"),
            "distance_text": w.get("distance_text", ""),
        }
        for w in structure.get("walls", [])
    ]

    corners = [
        {
            "label": c.get("label", "corner"),
            "corner_type": c.get("corner_type", "corner"),
            "bbox": _norm_bbox(c["bbox"], width, height),
            "distance_ft": c.get("distance_ft"),
            "distance_text": c.get("distance_text", ""),
        }
        for c in structure.get("corners", [])
    ]

    turns = [
        {
            "label": t.get("label"),
            "direction": t.get("direction", "unknown"),
            "bbox": _norm_bbox(t["bbox"], width, height),
            "distance_ft": t.get("distance_ft"),
            "distance_text": t.get("distance_text", ""),
        }
        for t in structure.get("turns", [])
    ]

    depth_obs = [
        {
            "label": "obstacle",
            "bbox": _norm_bbox(d["bbox"], width, height),
            "distance_ft": d.get("distance_ft"),
            "distance_text": d.get("distance_text", ""),
        }
        for d in results.get("depth_obstacles", [])
    ]

    lights = [
        {
            "state": light.get("state", "unknown"),
            "bbox": _norm_bbox(light["bbox"], width, height),
            "distance_text": light.get("distance_text", ""),
        }
        for light in traffic.get("traffic_lights", [])
        if light.get("state") != "unknown"
    ]

    crosswalk = traffic.get("crosswalk", {})
    crosswalk_payload = None
    if crosswalk.get("detected") and crosswalk.get("bbox"):
        crosswalk_payload = {
            "bbox": _norm_bbox(crosswalk["bbox"], width, height),
            "distance_text": crosswalk.get("distance_text", ""),
        }

    corridor = free_space.get("corridor")
    corridor_payload = None
    if corridor is not None:
        corridor_payload = {
            "left": round(corridor["left"] / width, 4),
            "right": round(corridor["right"] / width, 4),
            "center": round(corridor["center"] / width, 4),
        }

    all_dists = [
        item["distance_ft"]
        for item in (
            scene.get("hazards", [])
            + results.get("stair_detections", [])
            + results.get("surface_hazards", [])
            + results.get("depth_obstacles", [])
            + structure.get("walls", [])
            + structure.get("corners", [])
            + structure.get("turns", [])
        )
        if item.get("distance_ft") is not None
    ]

    return {
        "alerts": alerts,
        "hazards": hazards,
        "stairs": stairs,
        "surface_hazards": surface,
        "walls": walls,
        "corners": corners,
        "turns": turns,
        "depth_obstacles": depth_obs,
        "traffic_lights": lights,
        "crosswalk": crosswalk_payload,
        "corridor": corridor_payload,
        "path_direction": path_data.get("path_direction", "unknown"),
        "free_direction": free_space.get("direction", "unknown"),
        "walkable_ratio": round(float(path_data.get("walkable_area_ratio", 0.0)), 2),
        "nearest_dist_ft": round(min(all_dists), 1) if all_dists else None,
        "latency_ms": round(latency_ms, 1),
    }


app = FastAPI(title="PathSense Mobile Server")
if MOBILE_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(MOBILE_DIR)), name="static")

_pipeline_state = None
_init_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_pipeline_state():
    global _pipeline_state
    if _pipeline_state is None:
        with _init_lock:
            if _pipeline_state is None:
                _pipeline_state = build_pipeline_state()
    return _pipeline_state


def _infer_decoded_frame(state, raw_bgr):
    original_shape = raw_bgr.shape[:2]
    frame_bgr = cv2.resize(
        raw_bgr,
        (pathsense_app.FRAME_WIDTH, pathsense_app.FRAME_HEIGHT),
    )
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    timestamp = time.perf_counter() - state["start_time"]

    with _infer_lock:
        pw = state["pipeline_kwargs"]
        res = pathsense_app.run_perception_pipeline(
            frame_rgb=frame_rgb,
            frame_bgr=frame_bgr,
            timestamp=timestamp,
            original_shape=original_shape,
            **pw,
        )
        res["traffic_data"] = state["traffic_analyzer"].analyze(
            frame_bgr,
            res["tracked_objects"],
            walkable_mask=res["path_data"]["walkable_mask"],
            original_shape=original_shape,
        )
        alerts = pw["speech_worker"].drain_messages()
        return res, alerts


@app.get("/")
async def index():
    return FileResponse(str(MOBILE_DIR / "index.html"))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_frame(request: Request):
    frame_bytes = await request.body()
    if not frame_bytes:
        return {"error": "empty_frame"}

    np_buf = np.frombuffer(frame_bytes, dtype=np.uint8)
    raw_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if raw_bgr is None:
        return {"error": "invalid_frame"}

    state = await asyncio.to_thread(get_pipeline_state)
    t0 = time.perf_counter()
    results, alerts = await asyncio.to_thread(_infer_decoded_frame, state, raw_bgr)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return serialize_results(
        results,
        alerts,
        latency_ms,
        pathsense_app.FRAME_WIDTH,
        pathsense_app.FRAME_HEIGHT,
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Phone connected to /ws")
    state = await asyncio.to_thread(get_pipeline_state)

    latest_queue = asyncio.Queue(maxsize=1)

    async def _reader():
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if not data:
                    continue
                if latest_queue.full():
                    try:
                        latest_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                await latest_queue.put(data)
        except WebSocketDisconnect:
            pass
        finally:
            if latest_queue.full():
                try:
                    latest_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await latest_queue.put(None)

    reader_task = asyncio.create_task(_reader())

    try:
        while True:
            frame_bytes = await latest_queue.get()
            if frame_bytes is None:
                break

            np_buf = np.frombuffer(frame_bytes, dtype=np.uint8)
            raw_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
            if raw_bgr is None:
                continue

            t0 = time.perf_counter()
            results, alerts = await asyncio.to_thread(
                _infer_decoded_frame, state, raw_bgr
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0

            payload = serialize_results(
                results,
                alerts,
                latency_ms,
                pathsense_app.FRAME_WIDTH,
                pathsense_app.FRAME_HEIGHT,
            )
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        reader_task.cancel()
        try:
            await reader_task
        except asyncio.CancelledError:
            pass


if __name__ == "__main__":
    no_ssl = "--no-ssl" in sys.argv
    port = int(os.environ.get("PATHSENSE_PORT", "8000"))
    lan_ip = get_lan_ip()

    print("\nPreloading PathSense models...")
    get_pipeline_state()

    print("\n==========================================")
    print(" PathSense Mobile App Server")
    print("==========================================")

    if no_ssl:
        print(f" Open on laptop/USB ADB: http://localhost:{port}")
        print(f" Open on LAN (no cam):   http://{lan_ip}:{port}")
        uvicorn.run(app, host="0.0.0.0", port=port)
    else:
        cert_file, key_file = ensure_self_signed_cert(lan_ip)
        print(f" Open on your phone:     https://{lan_ip}:{port}")
        print(f" Open on this laptop:    https://localhost:{port}")
        print(" (Accept the self-signed certificate warning once in your phone browser.)")
        print("==========================================\n")
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=port,
            ssl_certfile=cert_file,
            ssl_keyfile=key_file,
        )
