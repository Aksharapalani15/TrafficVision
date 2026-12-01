"""Builds a strictly factual data context for the Gemini Traffic Chatbot."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional


def build_chatbot_context(result: Optional[Dict], source_label: str = "Recorded Video Analysis") -> Dict:
    """Extract real TrafficVision metrics, intervals, transitions, forecast, and advisory."""
    if not result or not result.get("analysis"):
        return {
            "available": False,
            "source_label": source_label,
            "reason": "No traffic video or live camera session has been analyzed yet.",
        }

    analysis = result["analysis"]
    tracking = result.get("tracking_summary", {})
    intervals: List[Dict] = analysis.get("intervals", [])
    advisory = result.get("advisory", {})
    forecast = analysis.get("forecast", {})
    info = result.get("video_info", {})

    peak_interval = None
    if intervals:
        peak = max(intervals, key=lambda item: float(item.get("avg_vehicles", 0.0)))
        peak_interval = {
            "label": peak.get("label"),
            "avg_vehicles": peak.get("avg_vehicles"),
            "peak_vehicles": peak.get("peak_vehicles"),
            "condition": peak.get("condition"),
        }

    transitions = analysis.get("transitions") or []
    if not transitions and intervals:
        for item in intervals:
            cond = item.get("condition")
            if cond and (not transitions or transitions[-1] != cond):
                transitions.append(cond)

    return {
        "available": True,
        "source_label": source_label,
        "source_name": Path(str(info.get("path", source_label))).name,
        "frames_processed": int(result.get("frames_processed", 0)),
        "total_frame_detections": int(tracking.get("total_frame_detections", 0)),
        "total_unique_vehicles": int(analysis.get("total_unique_vehicles", 0)),
        "avg_vehicles_per_frame": float(analysis.get("avg_vehicles_per_frame", 0.0)),
        "traffic_condition": analysis.get("live_condition") or analysis.get("traffic_condition", "LOW"),
        "class_counts": dict(analysis.get("class_counts", {})),
        "most_frequent_category": dict(analysis.get("most_frequent_category", {})),
        "interval_count": len(intervals),
        "intervals": [
            {
                "label": it.get("label"),
                "avg_vehicles": it.get("avg_vehicles"),
                "peak_vehicles": it.get("peak_vehicles"),
                "condition": it.get("condition"),
            }
            for it in intervals
        ],
        "peak_interval": peak_interval,
        "transitions": transitions,
        "forecast": {
            "method": "Simple Moving Average (SARIMA is not implemented in this project)",
            "available": bool(forecast.get("available")),
            "estimated_avg_vehicles": forecast.get("estimated_avg_vehicles"),
            "estimated_condition": forecast.get("estimated_condition"),
            "reason": forecast.get("reason"),
        },
        "zone_stats": {
            k: {
                "label": v.get("label"),
                "avg_detections_per_frame": v.get("avg_detections_per_frame"),
                "total_detections": v.get("total_detections"),
                "condition": v.get("condition"),
            }
            for k, v in (analysis.get("zone_stats") or {}).items()
            if k != "ALL"
        },
        "advisory": {
            "priority": advisory.get("priority"),
            "observation": advisory.get("traffic_observation"),
            "advisory": advisory.get("advisory"),
            "recommended_actions": advisory.get("recommended_actions", []),
        },
        "live_events": result.get("events", [])[-10:],
        "last_observation_time": result.get("last_observation_time"),
    }


def format_context_for_prompt(ctx: Dict) -> str:
    """Format the factual context dictionary into a clear prompt section for Gemini."""
    if not ctx.get("available"):
        return f"STATUS: NO DATA AVAILABLE ({ctx.get('reason', 'No video or live stream processed yet.')})"

    cls_counts = ctx["class_counts"]
    lines = [
        f"DATA SOURCE: {ctx['source_label']} ({ctx['source_name']})",
        f"FRAMES PROCESSED: {ctx['frames_processed']}",
        f"TOTAL FRAME DETECTIONS (summed across frames): {ctx['total_frame_detections']}",
        f"TOTAL UNIQUE VEHICLES COUNTED: {ctx['total_unique_vehicles']}",
        f"AVERAGE DETECTIONS PER FRAME: {ctx['avg_vehicles_per_frame']:.2f}",
        f"CURRENT TRAFFIC CONDITION: {ctx['traffic_condition']} "
        "(Thresholds: <5.0 LOW, 5.0 to <12.0 MODERATE, >=12.0 HIGH)",
        "UNIQUE VEHICLE CATEGORY COUNTS: "
        f"cars={cls_counts.get('car', 0)}, buses={cls_counts.get('bus', 0)}, "
        f"trucks={cls_counts.get('truck', 0)}, motorcycles={cls_counts.get('motorcycle', 0)}",
        f"MOST FREQUENT CATEGORY: {ctx['most_frequent_category'].get('category', 'None')} "
        f"({ctx['most_frequent_category'].get('count', 0)})",
    ]

    if ctx.get("last_observation_time"):
        lines.append(f"LAST OBSERVATION TIMESTAMP: {ctx['last_observation_time']}")

    if ctx.get("transitions"):
        lines.append("TRAFFIC CONDITION TRANSITIONS: " + " -> ".join(ctx["transitions"]))
    else:
        lines.append("TRAFFIC CONDITION TRANSITIONS: None recorded yet.")

    if ctx.get("peak_interval"):
        p = ctx["peak_interval"]
        lines.append(
            f"PEAK TRAFFIC INTERVAL: {p['label']} "
            f"(avg={p['avg_vehicles']:.2f}/frame, peak={p['peak_vehicles']}, condition={p['condition']})"
        )
    else:
        lines.append("PEAK TRAFFIC INTERVAL: Unavailable (no interval timeline recorded).")

    if ctx["intervals"]:
        iv_str = "; ".join(
            f"{it['label']}: {it['avg_vehicles']:.2f}/frame ({it['condition']})"
            for it in ctx["intervals"][:15]
        )
        lines.append(f"OBSERVATION INTERVALS ({ctx['interval_count']} total): {iv_str}")

    fc = ctx["forecast"]
    if fc["available"]:
        lines.append(
            f"FORECAST ({fc['method']}): Next interval estimated at "
            f"{fc['estimated_avg_vehicles']:.2f} avg vehicles/frame ({fc['estimated_condition']})."
        )
    else:
        lines.append(f"FORECAST ({fc['method']}): Unavailable ({fc.get('reason')}).")

    if ctx.get("zone_stats"):
        z_str = "; ".join(
            f"{z['label']}: {z['avg_detections_per_frame']:.2f}/frame ({z['condition']}, {z['total_detections']} detections)"
            for z in ctx["zone_stats"].values()
        )
        lines.append(f"CAMERA ROI ZONE STATS: {z_str}")

    adv = ctx.get("advisory", {})
    if adv.get("advisory"):
        lines.append(f"EXISTING ADVISORY (Priority {adv.get('priority')}): {adv.get('advisory')}")
        actions = adv.get("recommended_actions") or []
        if actions:
            lines.append("EXISTING RECOMMENDED ACTIONS: " + " | ".join(actions))

    if ctx.get("live_events"):
        ev_str = "; ".join(f"[{e['timestamp']}] {e['event']}" for e in ctx["live_events"])
        lines.append(f"RECENT LIVE EVENTS: {ev_str}")

    return "\n".join(lines)
