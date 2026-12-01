"""Tests for Live Monitoring, Interactive Congestion Map, and Gemini Traffic Chatbot."""

from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from congestion_map import (
    classify_detection_zone,
    compute_frame_zone_counts,
    compute_transition_history,
    render_interactive_junction_svg,
    summarize_zone_stats,
)
from live_monitoring import LiveMonitorSession, release_all_cameras
from traffic_chatbot import (
    PREDEFINED_QUESTIONS,
    ask_traffic_chatbot,
    build_chatbot_context,
    format_context_for_prompt,
)


class _FakeUnavailableCapture:
    def __init__(self, idx):
        self.released = False

    def isOpened(self):
        return False

    def release(self):
        self.released = True


class _FakeVideoCapture:
    """Mock capture backed by real OpenCV frames (or sample video frames)."""

    def __init__(self, frames):
        self._frames = list(frames)
        self._idx = 0
        self.released = False

    def isOpened(self):
        return not self.released

    def get(self, prop_id):
        if not self._frames:
            return 0
        h, w = self._frames[0].shape[:2]
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return w
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return h
        return 0

    def read(self):
        if self.released or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self):
        self.released = True


# ---- 1. Live Monitoring Tests ----

def test_live_camera_unavailable_handled_gracefully():
    release_all_cameras()
    session = LiveMonitorSession(session_key="test_unavail")
    ok, msg = session.start(camera_index=9, capture_factory=_FakeUnavailableCapture, model=object())
    assert ok is False
    assert "unavailable" in msg.lower()
    assert session.is_running is False
    assert session.camera_status == "Unavailable"
    assert any("unavailable" in e["event"].lower() for e in session.events)


def test_live_monitoring_start_step_stop_and_release(monkeypatch):
    release_all_cameras()
    frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
    fake_cap = _FakeVideoCapture(frames)

    # Mock detect_frame inside live_monitoring.monitor so test runs deterministically
    # with escalating detections to verify rolling-window condition transitions.
    call_counter = {"n": 0}

    def fake_detect_frame(frame, frame_id=None, timestamp=None, model=None, conf=None):
        call_counter["n"] += 1
        n = call_counter["n"]
        # First 2 frames: 2 cars (LOW); next 3 frames: 8 cars (triggers MODERATE rolling avg)
        count = 2 if n <= 2 else 8
        dets = [
            {
                "class": "car",
                "class_id": 2,
                "confidence": 0.9,
                "bbox": {"x1": 50 + i * 30, "y1": 220, "x2": 75 + i * 30, "y2": 260},
            }
            for i in range(count)
        ]
        return {"frame_id": frame_id, "timestamp": timestamp, "detections": dets}

    import live_monitoring.monitor as mon
    monkeypatch.setattr(mon, "detect_frame", fake_detect_frame)

    session = LiveMonitorSession(session_key="test_live_flow", rolling_window_size=5)
    ok, _ = session.start(camera_index=0, capture_factory=lambda idx: fake_cap, model=object())
    assert ok is True
    assert session.is_running is True
    assert session.camera_status == "Connected"

    for _ in range(5):
        out = session.step()
        assert out["ok"] is True
        assert out["annotated_rgb"].shape == (480, 640, 3)

    assert session.frames_processed == 5
    assert session.current_condition == "MODERATE"
    assert any("changed from LOW to MODERATE" in e["event"] for e in session.events)

    live_res = session.to_dashboard_result()
    assert live_res is not None
    assert live_res["source_mode"] == "live"
    assert live_res["analysis"]["total_unique_vehicles"] > 0
    assert live_res["analysis"]["zone_stats"]["ALL"]["total_detections"] == 28
    assert live_res["advisory"]["status"] == "success"

    session.stop()
    assert session.is_running is False
    assert fake_cap.released is True
    assert any("Monitoring stopped" in e["event"] for e in session.events)


# ---- 2. Interactive Congestion Transition Map Tests ----

def test_roi_zone_classification_and_summary():
    # 1000x1000 frame: verify A (top), B (mid-left), C (mid-right), D (bottom)
    assert classify_detection_zone({"x1": 400, "y1": 50, "x2": 500, "y2": 150}, 1000, 1000) == "ZONE_A"
    assert classify_detection_zone({"x1": 100, "y1": 450, "x2": 200, "y2": 550}, 1000, 1000) == "ZONE_B"
    assert classify_detection_zone({"x1": 600, "y1": 450, "x2": 700, "y2": 550}, 1000, 1000) == "ZONE_C"
    assert classify_detection_zone({"x1": 400, "y1": 800, "x2": 500, "y2": 900}, 1000, 1000) == "ZONE_D"

    dets = [
        {"class": "car", "bbox": {"x1": 400, "y1": 50, "x2": 500, "y2": 150}},
        {"class": "bus", "bbox": {"x1": 100, "y1": 450, "x2": 200, "y2": 550}},
    ]
    z_counts = compute_frame_zone_counts(dets, 1000, 1000)
    assert z_counts["ZONE_A"]["car"] == 1
    assert z_counts["ZONE_B"]["bus"] == 1
    assert z_counts["ZONE_C"]["total"] == 0

    summary = summarize_zone_stats([{"detections": 2, "car": 1, "bus": 1, "truck": 0, "motorcycle": 0, "zones": z_counts}])
    assert summary["ALL"]["total_detections"] == 2
    assert summary["ZONE_A"]["total_detections"] == 1
    assert summary["ZONE_B"]["total_detections"] == 1

    svg_html = render_interactive_junction_svg(summary, selected_zone="ZONE_B", source_label="Live Camera Monitoring", interval_label="0s–2s")
    assert "ZONE B" in svg_html
    assert "Live Camera Monitoring" in svg_html
    assert "0s–2s" in svg_html


def test_transition_history_collapses_consecutive_duplicates():
    intervals = [
        {"condition": "LOW"},
        {"condition": "LOW"},
        {"condition": "MODERATE"},
        {"condition": "HIGH"},
        {"condition": "MODERATE"},
    ]
    assert compute_transition_history(intervals) == ["LOW", "MODERATE", "HIGH", "MODERATE"]


# ---- 3. Gemini AI Traffic Chatbot Tests ----

def _sample_result(source_mode="recorded"):
    return {
        "source_mode": source_mode,
        "frames_processed": 20,
        "video_info": {"path": "sample_traffic.mp4"},
        "tracking_summary": {"total_frame_detections": 180},
        "analysis": {
            "total_unique_vehicles": 25,
            "avg_vehicles_per_frame": 9.0,
            "traffic_condition": "MODERATE",
            "class_counts": {"car": 18, "bus": 3, "truck": 2, "motorcycle": 2},
            "most_frequent_category": {"category": "Car", "count": 18},
            "intervals": [
                {"interval_index": 1, "label": "0s–2s", "avg_vehicles": 4.0, "peak_vehicles": 5, "condition": "LOW"},
                {"interval_index": 2, "label": "2s–4s", "avg_vehicles": 13.5, "peak_vehicles": 15, "condition": "HIGH"},
                {"interval_index": 3, "label": "4s–6s", "avg_vehicles": 9.5, "peak_vehicles": 11, "condition": "MODERATE"},
            ],
            "transitions": ["LOW", "HIGH", "MODERATE"],
            "forecast": {
                "available": True,
                "estimated_avg_vehicles": 9.0,
                "estimated_condition": "MODERATE",
                "reason": None,
            },
            "zone_stats": {},
        },
        "advisory": {
            "priority": "Medium",
            "traffic_observation": "25 vehicles observed.",
            "advisory": "Moderate congestion detected.",
            "recommended_actions": ["Review signal timings."],
        },
    }


def test_chatbot_predefined_and_custom_questions_with_mocked_gemini():
    ctx = build_chatbot_context(_sample_result("recorded"), source_label="Recorded Video Analysis")
    prompt_str = format_context_for_prompt(ctx)
    assert "MODERATE" in prompt_str
    assert "cars=18" in prompt_str
    assert "2s–4s" in prompt_str
    assert "LOW -> HIGH -> MODERATE" in prompt_str

    captured_prompts = []

    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            captured_prompts.append(contents)
            return SimpleNamespace(text="Based on the recorded data, traffic is MODERATE (9.00/frame).")

    fake_client = SimpleNamespace(models=_FakeModels())

    for q in PREDEFINED_QUESTIONS + ["How many buses were counted?"]:
        reply = ask_traffic_chatbot(q, ctx, history=[{"role": "user", "content": "hi"}], client=fake_client)
        assert reply["ok"] is True
        assert reply["source"] == "gemini"
        assert "MODERATE" in reply["answer"]

    assert len(captured_prompts) == 5
    assert "How many buses were counted?" in captured_prompts[-1]


def test_chatbot_missing_data_missing_key_and_api_error(monkeypatch):
    no_data_ctx = build_chatbot_context(None)
    r_empty = ask_traffic_chatbot("What is the condition?", no_data_ctx)
    assert r_empty["ok"] is False
    assert r_empty["source"] == "no_data"

    ctx = build_chatbot_context(_sample_result("live"), source_label="Live Camera Monitoring")
    assert ctx["source_label"] == "Live Camera Monitoring"

    monkeypatch.setenv("GEMINI_API_KEY", "")
    r_nokey = ask_traffic_chatbot("What is the condition?", ctx)
    assert r_nokey["ok"] is False
    assert r_nokey["source"] == "missing_key"

    class _ErrModels:
        def generate_content(self, **kwargs):
            from google.genai import errors as genai_errors
            raise genai_errors.ClientError(404, {"error": {"code": 404, "message": "Model not found", "status": "NOT_FOUND"}}, None)

    r_404 = ask_traffic_chatbot("What is the condition?", ctx, client=SimpleNamespace(models=_ErrModels()))
    assert r_404["ok"] is False
    assert r_404["source"] == "api_error"
    assert r_404["status_code"] == 404
    assert "404" in r_404["answer"]
    assert "not found" in r_404["answer"].lower()

    class _QuotaModels:
        def generate_content(self, **kwargs):
            from google.genai import errors as genai_errors
            raise genai_errors.ClientError(429, {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}}, None)

    r_quota = ask_traffic_chatbot("What is the condition?", ctx, client=SimpleNamespace(models=_QuotaModels()))
    assert r_quota["ok"] is False
    assert r_quota["source"] == "api_error"
    assert r_quota["status_code"] == 429
    assert "429" in r_quota["answer"]
    assert "quota" in r_quota["answer"].lower()
