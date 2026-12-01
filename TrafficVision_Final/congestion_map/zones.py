"""Actual camera-frame Region of Interest (ROI) zone calculations and condition transitions."""

from __future__ import annotations

from typing import Dict, List

from traffic_analysis.analyzer import classify_traffic_condition

ZONE_KEYS = ("ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D")

ZONE_LABELS = {
    "ALL": "All Zones (Overall Camera)",
    "ZONE_A": "Zone A – Main Approach (Upper Frame)",
    "ZONE_B": "Zone B – Left Section (Mid-Left Frame)",
    "ZONE_C": "Zone C – Right Section (Mid-Right Frame)",
    "ZONE_D": "Zone D – Junction Foreground (Lower Frame)",
}

ZONE_COLORS = {
    "LOW": "#2ECC71",       # Green
    "MODERATE": "#F4C430",  # Yellow
    "HIGH": "#FF7A45",      # Orange
}


def classify_detection_zone(bbox: Dict, frame_width: int, frame_height: int) -> str:
    """Assign a detection bbox to one of the four camera-frame ROI zones using its center."""
    w = max(1, int(frame_width))
    h = max(1, int(frame_height))
    cx = (float(bbox["x1"]) + float(bbox["x2"])) / 2.0
    cy = (float(bbox["y1"]) + float(bbox["y2"])) / 2.0

    if cy < 0.38 * h:
        return "ZONE_A"
    if cy <= 0.72 * h:
        return "ZONE_B" if cx < 0.45 * w else "ZONE_C"
    return "ZONE_D"


def compute_frame_zone_counts(detections: List[Dict], frame_width: int, frame_height: int) -> Dict[str, Dict[str, int]]:
    """Count actual detections and vehicle classes inside each ROI zone for one frame."""
    counts: Dict[str, Dict[str, int]] = {
        z: {"total": 0, "car": 0, "bus": 0, "truck": 0, "motorcycle": 0}
        for z in ZONE_KEYS
    }
    for det in detections:
        bbox = det.get("bbox")
        if not bbox:
            continue
        zone = classify_detection_zone(bbox, frame_width, frame_height)
        counts[zone]["total"] += 1
        cls_name = str(det.get("class", "")).lower()
        if cls_name in counts[zone]:
            counts[zone][cls_name] += 1
    return counts


def summarize_zone_stats(frame_entries: List[Dict]) -> Dict[str, Dict]:
    """Aggregate actual ROI zone statistics across a list of frame timeline entries."""
    n_frames = len(frame_entries)
    stats: Dict[str, Dict] = {}

    # Overall ("ALL") first
    overall_total = sum(int(f.get("detections", 0)) for f in frame_entries)
    overall_avg = round(overall_total / n_frames, 2) if n_frames > 0 else 0.0
    overall_cond, _ = classify_traffic_condition(overall_avg)
    overall_classes = {
        cls_name: sum(int(f.get(cls_name, 0)) for f in frame_entries)
        for cls_name in ("car", "bus", "truck", "motorcycle")
    }
    stats["ALL"] = {
        "zone_key": "ALL",
        "label": ZONE_LABELS["ALL"],
        "frames_analyzed": n_frames,
        "total_detections": overall_total,
        "avg_detections_per_frame": overall_avg,
        "condition": overall_cond,
        "color": ZONE_COLORS[overall_cond],
        "class_counts": overall_classes,
    }

    for z in ZONE_KEYS:
        z_total = 0
        z_classes = {"car": 0, "bus": 0, "truck": 0, "motorcycle": 0}
        for entry in frame_entries:
            z_data = entry.get("zones", {}).get(z)
            if not z_data:
                continue
            z_total += int(z_data.get("total", 0))
            for cls_name in z_classes:
                z_classes[cls_name] += int(z_data.get(cls_name, 0))
        z_avg = round(z_total / n_frames, 2) if n_frames > 0 else 0.0
        z_cond, _ = classify_traffic_condition(z_avg)
        stats[z] = {
            "zone_key": z,
            "label": ZONE_LABELS[z],
            "frames_analyzed": n_frames,
            "total_detections": z_total,
            "avg_detections_per_frame": z_avg,
            "condition": z_cond,
            "color": ZONE_COLORS[z_cond],
            "class_counts": z_classes,
        }

    return stats


def compute_transition_history(intervals: List[Dict]) -> List[str]:
    """Return ordered condition transitions (collapsing consecutive duplicates), e.g. ['LOW', 'MODERATE']."""
    transitions: List[str] = []
    for item in intervals:
        cond = item.get("condition")
        if not cond:
            continue
        if not transitions or transitions[-1] != cond:
            transitions.append(cond)
    return transitions
