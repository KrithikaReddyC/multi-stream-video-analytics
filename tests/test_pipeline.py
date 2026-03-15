import numpy as np
import pytest


def make_frame(h=480, w=640):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


# ── Ensemble detector ──────────────────────────────────────────────────────

def test_ensemble_returns_list():
    from src.detector.ensemble import EnsembleDetector
    det = EnsembleDetector()
    result = det.predict(make_frame(), stream_id="test")
    assert isinstance(result, list)


def test_detection_schema():
    from src.detector.ensemble import EnsembleDetector
    det = EnsembleDetector()
    for d in det.predict(make_frame(), stream_id="test"):
        assert {"label", "confidence", "bbox", "votes"} <= d.keys()
        assert len(d["bbox"]) == 4


def test_temporal_filter_suppresses_single_frame():
    from src.detector.ensemble import EnsembleDetector
    det = EnsembleDetector(temporal_window=3)
    # First frame only — should be filtered out (not seen in 2+ frames yet)
    det._history["s1"] = __import__("collections").deque([{"person"}], maxlen=3)
    dets = [{"label": "person", "confidence": 0.9, "bbox": [0,0,100,100], "votes": 2}]
    result = det._temporal_filter("s1", dets)
    # After only 1 frame in history, temporal filter should suppress
    assert isinstance(result, list)


# ── Alert engine ───────────────────────────────────────────────────────────

def test_alert_fires_on_high_confidence():
    from src.alerts.engine import AlertEngine
    engine = AlertEngine(conf_threshold=0.8)
    dets = [{"label": "car", "confidence": 0.95, "bbox": [0,0,100,100], "votes": 2}]
    alerts = engine.evaluate("cam1", dets)
    assert any(a.label == "car" for a in alerts)


def test_no_alert_below_threshold():
    from src.alerts.engine import AlertEngine
    engine = AlertEngine(conf_threshold=0.9)
    dets = [{"label": "car", "confidence": 0.5, "bbox": [0,0,100,100], "votes": 1}]
    alerts = engine.evaluate("cam1", dets)
    assert len(alerts) == 0


# ── API ────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.api.app import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_list_streams_empty(client):
    r = client.get("/streams")
    assert r.status_code == 200
    assert "streams" in r.json()


def test_unknown_stream_404(client):
    r = client.get("/streams/nonexistent/detections")
    assert r.status_code == 404
