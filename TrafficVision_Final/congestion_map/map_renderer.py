"""Interactive SVG road-junction congestion map matching TrafficVision's pastel theme."""

from __future__ import annotations

import html
from typing import Dict

from .zones import ZONE_COLORS, ZONE_LABELS


def render_interactive_junction_svg(
    zone_stats: Dict[str, Dict],
    selected_zone: str = "ALL",
    source_label: str = "Recorded Video Analysis",
    interval_label: str = "Overall Video",
) -> str:
    """Render an illustrative top-view junction map colored by actual ROI zone densities."""
    overall = zone_stats.get("ALL", {})
    active = zone_stats.get(selected_zone, overall)

    overall_cond = overall.get("condition", "LOW")
    overall_color = ZONE_COLORS.get(overall_cond, "#2ECC71")

    def _zone_color(key: str) -> str:
        return ZONE_COLORS.get(zone_stats.get(key, {}).get("condition", "LOW"), "#2ECC71")

    def _zone_avg(key: str) -> float:
        return float(zone_stats.get(key, {}).get("avg_detections_per_frame", 0.0))

    def _stroke_attr(key: str) -> str:
        if selected_zone == key:
            return 'stroke="#2D2121" stroke-width="4" stroke-dasharray="none"'
        return f'stroke="{_zone_color(key)}" stroke-width="2"'

    def _opacity_attr(key: str) -> str:
        if selected_zone in ("ALL", key):
            return "0.52"
        return "0.24"

    z_a_col, z_b_col, z_c_col, z_d_col = (
        _zone_color("ZONE_A"),
        _zone_color("ZONE_B"),
        _zone_color("ZONE_C"),
        _zone_color("ZONE_D"),
    )
    active_label = html.escape(str(active.get("label", ZONE_LABELS.get(selected_zone, "Overall"))))
    active_cond = html.escape(str(active.get("condition", overall_cond)))
    active_color = ZONE_COLORS.get(active_cond, overall_color)
    active_avg = float(active.get("avg_detections_per_frame", 0.0))
    active_total = int(active.get("total_detections", 0))

    return f"""
    <div style="font-family:'Plus Jakarta Sans', system-ui, sans-serif; background:linear-gradient(145deg,#FFFDF9,#FBF1E3);
                border:1px solid #ECD8C3; border-radius:20px; padding:16px; box-shadow:0 8px 22px rgba(130,88,60,0.08);">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
        <div>
          <div style="font-size:15px; font-weight:800; color:#2D2121;">
            Interactive Junction Congestion Map &mdash; {html.escape(interval_label)}
          </div>
          <div style="font-size:12px; color:#6A5757;">
            Source: <b>{html.escape(source_label)}</b> &bull; Zones A&ndash;D map to actual camera frame ROIs (not GPS coordinates)
          </div>
        </div>
        <div style="background:{active_color}; color:#FFFFFF; font-weight:800; font-size:12px; padding:6px 14px; border-radius:999px; box-shadow:0 3px 10px rgba(0,0,0,0.12);">
          {active_cond} &bull; {active_avg:.2f} / frame
        </div>
      </div>

      <svg viewBox="0 0 760 350" width="100%" height="315" xmlns="http://www.w3.org/2000/svg" style="display:block; border-radius:16px; background:#F5EAD8;">
        <defs>
          <linearGradient id="roadV2" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#3E3A42"/>
            <stop offset="50%" stop-color="#4A454F"/>
            <stop offset="100%" stop-color="#3E3A42"/>
          </linearGradient>
          <linearGradient id="roadH2" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#3E3A42"/>
            <stop offset="50%" stop-color="#4A454F"/>
            <stop offset="100%" stop-color="#3E3A42"/>
          </linearGradient>
          <style>
            @keyframes pulseCore {{
              0% {{ opacity: 0.72; }}
              50% {{ opacity: 1.0; }}
              100% {{ opacity: 0.72; }}
            }}
            .core-pulse {{ animation: pulseCore 2.5s ease-in-out infinite; }}
          </style>
        </defs>

        <!-- Pastel corner blocks -->
        <rect x="14" y="14" width="268" height="96" rx="18" fill="#DDF5E8" stroke="#BCE5CF" stroke-width="1.5"/>
        <rect x="478" y="14" width="268" height="96" rx="18" fill="#FFE8DC" stroke="#F8CBB6" stroke-width="1.5"/>
        <rect x="14" y="240" width="268" height="96" rx="18" fill="#EFE8FF" stroke="#D8C9FA" stroke-width="1.5"/>
        <rect x="478" y="240" width="268" height="96" rx="18" fill="#FFF3C8" stroke="#F3DD93" stroke-width="1.5"/>

        <!-- Roads -->
        <rect x="300" y="0" width="160" height="350" fill="url(#roadV2)"/>
        <rect x="0" y="124" width="760" height="102" fill="url(#roadH2)"/>

        <!-- Lane dividers -->
        <line x1="380" y1="10" x2="380" y2="108" stroke="#FFFDF7" stroke-width="2.5" stroke-dasharray="10 10" opacity="0.72"/>
        <line x1="380" y1="242" x2="380" y2="340" stroke="#FFFDF7" stroke-width="2.5" stroke-dasharray="10 10" opacity="0.72"/>
        <line x1="12" y1="175" x2="278" y2="175" stroke="#FFFDF7" stroke-width="2.5" stroke-dasharray="10 10" opacity="0.72"/>
        <line x1="482" y1="175" x2="748" y2="175" stroke="#FFFDF7" stroke-width="2.5" stroke-dasharray="10 10" opacity="0.72"/>

        <!-- Zone A: Upper / Main Approach -->
        <rect x="310" y="12" width="140" height="98" rx="14" fill="{z_a_col}" opacity="{_opacity_attr('ZONE_A')}" {_stroke_attr('ZONE_A')}/>
        <rect x="320" y="34" width="120" height="44" rx="10" fill="#FFFDF9" opacity="0.93"/>
        <text x="380" y="53" text-anchor="middle" font-size="11" font-weight="800" fill="#2D2121">ZONE A (Main)</text>
        <text x="380" y="69" text-anchor="middle" font-size="11" font-weight="700" fill="{z_a_col}">{_zone_avg('ZONE_A'):.2f}/f &bull; {html.escape(zone_stats.get('ZONE_A', {}).get('condition', 'LOW'))}</text>

        <!-- Zone B: Left Section -->
        <rect x="16" y="132" width="268" height="86" rx="14" fill="{z_b_col}" opacity="{_opacity_attr('ZONE_B')}" {_stroke_attr('ZONE_B')}/>
        <rect x="78" y="153" width="144" height="44" rx="10" fill="#FFFDF9" opacity="0.93"/>
        <text x="150" y="172" text-anchor="middle" font-size="11" font-weight="800" fill="#2D2121">ZONE B (Left)</text>
        <text x="150" y="188" text-anchor="middle" font-size="11" font-weight="700" fill="{z_b_col}">{_zone_avg('ZONE_B'):.2f}/f &bull; {html.escape(zone_stats.get('ZONE_B', {}).get('condition', 'LOW'))}</text>

        <!-- Zone C: Right Section -->
        <rect x="476" y="132" width="268" height="86" rx="14" fill="{z_c_col}" opacity="{_opacity_attr('ZONE_C')}" {_stroke_attr('ZONE_C')}/>
        <rect x="538" y="153" width="144" height="44" rx="10" fill="#FFFDF9" opacity="0.93"/>
        <text x="610" y="172" text-anchor="middle" font-size="11" font-weight="800" fill="#2D2121">ZONE C (Right)</text>
        <text x="610" y="188" text-anchor="middle" font-size="11" font-weight="700" fill="{z_c_col}">{_zone_avg('ZONE_C'):.2f}/f &bull; {html.escape(zone_stats.get('ZONE_C', {}).get('condition', 'LOW'))}</text>

        <!-- Zone D: Lower / Foreground Junction -->
        <rect x="310" y="240" width="140" height="98" rx="14" fill="{z_d_col}" opacity="{_opacity_attr('ZONE_D')}" {_stroke_attr('ZONE_D')}/>
        <rect x="320" y="268" width="120" height="44" rx="10" fill="#FFFDF9" opacity="0.93"/>
        <text x="380" y="287" text-anchor="middle" font-size="11" font-weight="800" fill="#2D2121">ZONE D (Junction)</text>
        <text x="380" y="303" text-anchor="middle" font-size="11" font-weight="700" fill="{z_d_col}">{_zone_avg('ZONE_D'):.2f}/f &bull; {html.escape(zone_stats.get('ZONE_D', {}).get('condition', 'LOW'))}</text>

        <!-- Center Junction Summary Box -->
        <rect class="core-pulse" x="298" y="124" width="164" height="102" rx="16" fill="{active_color}" opacity="0.35" stroke="{active_color}" stroke-width="3"/>
        <rect x="310" y="138" width="140" height="74" rx="14" fill="#FFFDF9" opacity="0.97" stroke="{active_color}" stroke-width="2.5"/>
        <text x="380" y="157" text-anchor="middle" font-size="10" font-weight="800" fill="#6B5959">{'OVERALL CAMERA' if selected_zone == 'ALL' else selected_zone.replace('_', ' ')}</text>
        <text x="380" y="179" text-anchor="middle" font-size="17" font-weight="800" fill="#2D2121">{active_avg:.2f} / frame</text>
        <text x="380" y="198" text-anchor="middle" font-size="11" font-weight="700" fill="{active_color}">{active_total} detections</text>
      </svg>

      <!-- Legend & Selected Zone Summary -->
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-top:12px; font-size:12px; color:#4A3B3B;">
        <div style="display:flex; flex-wrap:wrap; gap:14px; align-items:center;">
          <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#2ECC71;margin-right:5px;"></span><b>Green:</b> LOW (&lt; 5.0 avg/frame)</span>
          <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#F4C430;margin-right:5px;"></span><b>Yellow:</b> MODERATE (5.0&ndash;11.99)</span>
          <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#FF7A45;margin-right:5px;"></span><b>Orange:</b> HIGH (&ge; 12.0)</span>
        </div>
        <div style="font-weight:700; color:#2D2121;">Selected: {active_label}</div>
      </div>
    </div>
    """
