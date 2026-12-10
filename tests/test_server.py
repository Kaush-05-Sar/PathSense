import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import server


class TestMobileServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Warm up pipeline state once for all endpoint tests.
        server.get_pipeline_state()
        cls.client = TestClient(server.app)

    def test_health_and_index(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn("PathSense", index.text)

    def test_analyze_endpoint_with_real_video_frame(self):
        cap = cv2.VideoCapture(str(PROJECT_ROOT / "data" / "videos" / "test_video.mp4"))
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)

        ok_enc, buf = cv2.imencode(".jpg", frame)
        self.assertTrue(ok_enc)

        resp = self.client.post(
            "/analyze",
            content=buf.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertNotIn("error", data)
        for key in (
            "alerts",
            "hazards",
            "stairs",
            "surface_hazards",
            "walls",
            "corners",
            "turns",
            "traffic_lights",
            "path_direction",
            "free_direction",
            "walkable_ratio",
            "nearest_dist_ft",
            "latency_ms",
        ):
            self.assertIn(key, data)

    def test_analyze_invalid_and_empty_frame(self):
        empty_resp = self.client.post("/analyze", content=b"")
        self.assertEqual(empty_resp.status_code, 200)
        self.assertEqual(empty_resp.json(), {"error": "empty_frame"})

        bad_resp = self.client.post("/analyze", content=b"not-an-image")
        self.assertEqual(bad_resp.status_code, 200)
        self.assertEqual(bad_resp.json(), {"error": "invalid_frame"})

    def test_websocket_endpoint(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        ok_enc, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok_enc)

        with self.client.websocket_connect("/ws") as ws:
            ws.send_bytes(buf.tobytes())
            data = ws.receive_json()
            self.assertIn("hazards", data)
            self.assertIn("walls", data)
            self.assertIn("turns", data)
            self.assertIn("corners", data)

    def test_self_signed_cert_tracks_lan_ip(self):
        orig_certs_dir = server.CERTS_DIR
        try:
            with tempfile.TemporaryDirectory() as tmp:
                server.CERTS_DIR = Path(tmp)
                cert_file, key_file = server.ensure_self_signed_cert("192.168.1.50")
                self.assertTrue(Path(cert_file).exists())
                self.assertTrue(Path(key_file).exists())
                self.assertTrue(server._cert_has_ip(cert_file, "192.168.1.50"))
                self.assertFalse(server._cert_has_ip(cert_file, "192.168.1.99"))

                # Switching LAN IP regenerates cert with the new IP in SANs.
                cert_file2, _ = server.ensure_self_signed_cert("192.168.1.99")
                self.assertTrue(server._cert_has_ip(cert_file2, "192.168.1.99"))
        finally:
            server.CERTS_DIR = orig_certs_dir


if __name__ == "__main__":
    unittest.main(verbosity=2)
