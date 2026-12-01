"""TrafficVision - Interactive ROI Congestion Transition Map module."""

from .map_renderer import render_interactive_junction_svg
from .zones import (
    ZONE_KEYS,
    ZONE_LABELS,
    classify_detection_zone,
    compute_frame_zone_counts,
    compute_transition_history,
    summarize_zone_stats,
)

__all__ = [
    "ZONE_KEYS",
    "ZONE_LABELS",
    "classify_detection_zone",
    "compute_frame_zone_counts",
    "compute_transition_history",
    "summarize_zone_stats",
    "render_interactive_junction_svg",
]
