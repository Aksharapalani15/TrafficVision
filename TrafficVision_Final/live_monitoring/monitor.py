"""OpenCV + YOLO11n live webcam traffic monitoring session manager."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2

from congestion_map.zones import compute_frame_zone_counts, compute_transition_history, summarize_zone_stats
from traffic_advisory import generate_advisory
from traffic_analysis import analyze_traffic, build_interval_timeline, classify_traffic_condition
from vehicle_counting import VehicleTracker, draw_tracked_vehicles
from vehicle_detection import detect_frame, load_model

# Track open cv2.VideoCapture handles so Streamlit reruns cannot leak camera devices.
_OPEN_CAPTURES: Dict[str, object] = {}


def release_all_cameras() -> None:
    """Safely release any tracked open camera captures."""
    for key in list(_OPEN_CAPTURES.keys()):
        cap = _OPEN_CAPTURES.pop(key, None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


class LiveMonitorSession:
    """Stateful live camera monitor reusing Member 1 detection and Member 2 tracking."""

    def __init__(self, session_key: str = "default", rolling_window_size: int = 15) -> None:
        self.session_key = session_key
        self.rolling_window_size = max(1, int(rolling_window_size))
        self.reset()

    def reset(self) -> None:
        self.release_camera()
        self.camera_index: int = 0
        self.frame_width: int = 640
        self.frame_height: int = 480
        self.is_running: bool = False
        self.camera_status: str = "Disconnected"
        self.model = None
        self.tracker: Optional[VehicleTracker] = None
        self.rolling_window: deque = deque(maxlen=self.rolling_window_size)
        self.frame_timeline: List[Dict] = []
        self.events: List[Dict[str, str]] = []
        self.frames_processed: int = 0
        self.total_detections: int = 0
        self.latest_detections: int = 0
        self.latest_class_counts: Dict[str, int] = {"car": 0, "bus": 0, "truck": 0, "motorcycle": 0}
        self.current_condition: str = "LOW"
        self.rolling_avg: float = 0.0
        self.last_observation_time: str = "—"
        self.started_monotonic: Optional[float] = None
        self.last_frame_rgb = None
        self.last_error: Optional[str] = None

    def _log_event(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.events.append({"timestamp": stamp, "event": message})

    def release_camera(self) -> None:
        cap = _OPEN_CAPTURES.pop(self.session_key, None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def start(
        self,
        camera_index: int = 0,
        capture_factory: Optional[Callable[[int], object]] = None,
        model=None,
    ) -> Tuple[bool, str]:
        """Connect to the camera and prepare live detection & tracking."""
        if self.is_running and _OPEN_CAPTURES.get(self.session_key) is not None:
            return True, "Live monitoring is already active."

        self.reset()
        self.camera_index = int(camera_index)
        self.last_error = None

        try:
            self.model = model if model is not None else load_model()
        except Exception as exc:
            self.camera_status = "Error"
            self.last_error = f"Could not load YOLO model: {exc}"
            self._log_event(self.last_error)
            return False, self.last_error

        factory = capture_factory or cv2.VideoCapture
        try:
            cap = factory(self.camera_index)
        except Exception as exc:
            self.camera_status = "Unavailable"
            self.last_error = f"Camera {self.camera_index} could not be opened: {exc}"
            self._log_event(f"Camera {self.camera_index} unavailable.")
            return False, self.last_error

        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self.camera_status = "Unavailable"
            self.last_error = (
                f"Camera index {self.camera_index} is unavailable. "
                "Verify a webcam is connected and not used by another application."
            )
            self._log_event(f"Camera {self.camera_index} unavailable.")
            return False, self.last_error

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        self.frame_width = w if w > 0 else 640
        self.frame_height = h if h > 0 else 480
        self.tracker = VehicleTracker(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            min_hits=2,
        )

        _OPEN_CAPTURES[self.session_key] = cap
        self.is_running = True
        self.camera_status = "Connected"
        self.started_monotonic = time.monotonic()
        self._log_event(f"Camera {self.camera_index} connected ({self.frame_width}x{self.frame_height}).")
        self._log_event("Monitoring started.")
        return True, "Live monitoring started."

    def step(self, conf: float = 0.25) -> Dict:
        """Read and process one frame from the open camera."""
        cap = _OPEN_CAPTURES.get(self.session_key)
        if not self.is_running or cap is None:
            return {"ok": False, "error": "Live monitoring is not active."}

        ok, frame = cap.read()
        if not ok or frame is None:
            self.last_error = "Camera feed disconnected or returned an empty frame."
            self.stop(disconnected=True)
            return {"ok": False, "error": self.last_error}

        h, w = frame.shape[:2]
        self.frame_width, self.frame_height = w, h
        self.frames_processed += 1
        elapsed = round(max(0.0, time.monotonic() - (self.started_monotonic or time.monotonic())), 3)
        self.last_observation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.camera_status = "Monitoring"

        det_record = detect_frame(
            frame,
            frame_id=self.frames_processed,
            timestamp=elapsed,
            model=self.model,
            conf=conf,
        )
        detections = det_record["detections"]
        det_count = len(detections)
        self.total_detections += det_count
        self.latest_detections = det_count

        per_class = {"car": 0, "bus": 0, "truck": 0, "motorcycle": 0}
        for det in detections:
            cls_key = str(det.get("class", "")).lower()
            if cls_key in per_class:
                per_class[cls_key] += 1
        self.latest_class_counts = per_class

        tracked = self.tracker.update(detections, elapsed) if self.tracker else []
        unique_total = self.tracker.total_unique_vehicles if self.tracker else 0

        self.rolling_window.append(det_count)
        self.rolling_avg = round(sum(self.rolling_window) / len(self.rolling_window), 2)
        new_condition, _ = classify_traffic_condition(self.rolling_avg)

        if self.frames_processed > 1 and new_condition != self.current_condition:
            self._log_event(
                f"Traffic condition changed from {self.current_condition} to {new_condition} "
                f"(rolling avg {self.rolling_avg:.2f}/frame)."
            )
        self.current_condition = new_condition

        zones = compute_frame_zone_counts(detections, w, h)
        self.frame_timeline.append(
            {
                "frame_id": self.frames_processed,
                "timestamp": elapsed,
                "wall_time": self.last_observation_time,
                "detections": det_count,
                "unique_cumulative": unique_total,
                "zones": zones,
                **per_class,
            }
        )

        annotated_bgr = draw_tracked_vehicles(
            frame,
            tracked,
            unique_count=unique_total,
            frame_id=self.frames_processed,
            timestamp=elapsed,
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        self.last_frame_rgb = annotated_rgb

        return {
            "ok": True,
            "annotated_rgb": annotated_rgb,
            "frame_id": self.frames_processed,
            "detections": det_count,
            "unique_vehicles": unique_total,
            "condition": self.current_condition,
            "rolling_avg": self.rolling_avg,
            "timestamp": self.last_observation_time,
        }

    def stop(self, disconnected: bool = False) -> None:
        """Stop monitoring and release the camera cleanly."""
        was_running = self.is_running
        self.release_camera()
        self.is_running = False
        if self.tracker is not None and self.frames_processed > 0:
            self.tracker.finalize(frames_processed=self.frames_processed)
        if disconnected:
            self.camera_status = "Disconnected"
            if was_running:
                self._log_event("Monitoring stopped.")
                self._log_event(f"Camera {self.camera_index} disconnected.")
        else:
            if was_running:
                self.camera_status = "Stopped"
                self._log_event("Monitoring stopped.")
                self._log_event(f"Camera {self.camera_index} disconnected.")
            elif self.camera_status not in ("Unavailable", "Error"):
                self.camera_status = "Disconnected"

    def to_dashboard_result(self) -> Optional[Dict]:
        """Export live observations in the standard dashboard result structure."""
        if self.frames_processed == 0 or self.tracker is None:
            return None

        self.tracker.finalize(frames_processed=self.frames_processed)
        tracking_summary = self.tracker.get_summary()
        tracking_summary["frames_processed"] = self.frames_processed
        tracking_summary["total_frame_detections"] = self.total_detections
        tracking_summary["video_info"] = {
            "path": f"Live Camera {self.camera_index}",
            "width": self.frame_width,
            "height": self.frame_height,
            "fps": 0.0,
        }

        analysis = analyze_traffic(tracking_summary, frame_timeline=self.frame_timeline)
        # Override overall condition with the rolling-window live condition for live consistency
        if self.rolling_window:
            analysis["rolling_avg_per_frame"] = self.rolling_avg
            analysis["live_condition"] = self.current_condition
        analysis["zone_stats"] = summarize_zone_stats(self.frame_timeline)
        analysis["transitions"] = compute_transition_history(analysis.get("intervals", []))

        # Compute per-interval zone stats cleanly for interval selector in Congestion Map
        intervals = analysis.get("intervals", [])
        interval_zone_stats: Dict[int, Dict] = {}
        for item in intervals:
            s_sec, e_sec = item["start_sec"], item["end_sec"]
            idx = item["interval_index"]
            bucket = [
                f for f in self.frame_timeline
                if (s_sec <= f["timestamp"] < e_sec) or (idx == len(intervals) and f["timestamp"] == e_sec)
            ]
            if not bucket:
                bucket = [f for f in self.frame_timeline if item["label"].startswith("Frames") and True]
            interval_zone_stats[idx] = summarize_zone_stats(bucket) if bucket else analysis["zone_stats"]
        analysis["interval_zone_stats"] = interval_zone_stats

        advisory_input = {
            "cars": analysis["category_counts"]["cars"],
            "buses": analysis["category_counts"]["buses"],
            "trucks": analysis["category_counts"]["trucks"],
            "two_wheelers": analysis["category_counts"]["two_wheelers"],
            "congestion": analysis["advisory_congestion"],
        }
        advisory = generate_advisory(advisory_input, use_llm=False)

        return {
            "source_mode": "live",
            "output_video_path": "",
            "video_info": tracking_summary["video_info"],
            "frames_processed": self.frames_processed,
            "tracking_summary": tracking_summary,
            "analysis": analysis,
            "advisory": advisory,
            "processing_seconds": round(
                max(0.0, time.monotonic() - (self.started_monotonic or time.monotonic())), 2
            ),
            "last_observation_time": self.last_observation_time,
            "events": list(self.events),
            "camera_status": self.camera_status,
        }
