"""TrafficVision - Enhanced Interactive Streamlit Dashboard."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from congestion_map import ZONE_LABELS, compute_transition_history, render_interactive_junction_svg
from dashboard_components import (
    CATEGORY_LABELS,
    build_bar_chart,
    build_csv_report,
    build_donut_chart,
    build_forecast_chart,
    build_interval_heatmap,
    build_json_report,
    build_live_trend_chart,
    build_timeline_chart,
    inject_custom_css,
    render_condition_banner,
    render_junction_heatmap_svg,
    render_metric_card,
)
from live_monitoring import LiveMonitorSession
from pipeline import DEFAULT_OUTPUT_DIR, PROJECT_ROOT, process_traffic_video
from traffic_analysis import build_interval_timeline
from traffic_chatbot import PREDEFINED_QUESTIONS, ask_traffic_chatbot, build_chatbot_context
from vehicle_detection import ModelLoadError, VideoError

UPLOADS_DIR = DEFAULT_OUTPUT_DIR / "uploads"
SAMPLE_VIDEO_PATH = PROJECT_ROOT / "vehicle_detection" / "sample_data" / "traffic.mp4"


def _safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    return cleaned or "uploaded_video.mp4"


def _save_uploaded_video(uploaded_file) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    target = UPLOADS_DIR / f"{stamp}_{_safe_filename(uploaded_file.name)}"
    target.write_bytes(uploaded_file.getbuffer())
    return target


def _render_empty_notice(section_name: str) -> None:
    st.info(
        f"No processed video results yet for **{section_name}**. "
        "Open the **🎬 Video Analysis** tab to upload a traffic video (or use the built-in sample) "
        "and click **Process Video**."
    )


def _render_sidebar(result: dict | None) -> tuple[float, int, bool]:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0;">
                <div style="font-size:1.35rem; font-weight:800; color:#2D2121;">🚦 TrafficVision</div>
                <div style="font-size:0.83rem; color:#6A5757;">Smart Video Traffic Monitoring</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.subheader("⚙️ Processing Settings")
        conf_threshold = st.slider(
            "Detection Confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
            help="Minimum YOLO confidence score for vehicle detections.",
        )
        max_frames_val = st.number_input(
            "Max Frames (0 = full video)",
            min_value=0,
            value=0,
            step=25,
            help="Set a frame cap for a quick demonstration, or 0 to process the entire video.",
        )
        force_reprocess = st.checkbox(
            "Force re-process cached video",
            value=False,
            help="Unchecked reuses cached results when the same video and settings were already processed.",
        )

        st.divider()
        st.subheader("📌 Current Session")
        if result:
            info = result["video_info"]
            analysis = result["analysis"]
            st.markdown(f"**File:** `{Path(info.get('path', 'video')).name}`")
            st.markdown(f"**Frames:** `{result['frames_processed']}`")
            st.markdown(f"**Unique Vehicles:** `{analysis['total_unique_vehicles']}`")
            st.markdown(f"**Condition:** `{analysis['traffic_condition']}`")
        else:
            st.caption("Waiting for a traffic video to be processed.")

    return conf_threshold, int(max_frames_val), force_reprocess


def _render_overview_tab(result: dict | None) -> None:
    if not result:
        _render_empty_notice("Overview")
        return

    analysis = result["analysis"]
    cls_counts = analysis["class_counts"]
    top_cat = analysis["most_frequent_category"]
    condition = analysis["traffic_condition"]

    render_condition_banner(
        condition,
        f"Measured Density: {analysis['avg_vehicles_per_frame']} avg vehicles/frame • "
        f"{analysis['frames_processed']} frames analyzed",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card(
            "Total Unique Vehicles",
            analysis["total_unique_vehicles"],
            "🚘",
            "Tracked across video",
            "bg-coral",
        )
    with c2:
        render_metric_card("Cars", cls_counts["car"], "🚗", "Unique counted", "bg-peach")
    with c3:
        render_metric_card("Buses", cls_counts["bus"], "🚌", "Unique counted", "bg-lavender")
    with c4:
        render_metric_card("Trucks", cls_counts["truck"], "🚚", "Unique counted", "bg-butter")
    with c5:
        render_metric_card("Motorcycles", cls_counts["motorcycle"], "🏍️", "Unique counted", "bg-mint")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        render_metric_card(
            "Avg Vehicles / Frame",
            f"{analysis['avg_vehicles_per_frame']:.2f}",
            "📐",
            analysis["threshold_description"],
            "bg-ivory",
        )
    with s2:
        render_metric_card(
            "Most Frequent Category",
            top_cat["category"],
            "🏆",
            f"{top_cat['count']} unique vehicles detected" if top_cat["count"] > 0 else "No vehicles detected",
            "bg-lavender",
        )
    with s3:
        render_metric_card(
            "Processing Speed",
            f"{result['processing_seconds']} s",
            "⏱️",
            f"{result['frames_processed']} frames @ {result['video_info'].get('width', 0)}×{result['video_info'].get('height', 0)}",
            "bg-mint",
        )


def _get_live_session() -> LiveMonitorSession:
    if "live_session" not in st.session_state:
        st.session_state["live_session"] = LiveMonitorSession(session_key="streamlit_live")
    return st.session_state["live_session"]


def _stop_live_callback() -> None:
    session = st.session_state.get("live_session")
    if session is not None:
        session.stop(disconnected=False)
        live_res = session.to_dashboard_result()
        if live_res is not None:
            st.session_state["live_result"] = live_res


def _render_live_monitoring_mode(conf_threshold: float) -> None:
    session = _get_live_session()

    st.markdown(
        '<div class="tv-section-box">'
        '<div style="font-weight:700; font-size:1.05rem; margin-bottom:0.3rem;">Live Webcam Traffic Monitoring</div>'
        '<div style="font-size:0.88rem; color:#5C4B4B;">'
        'Connects to a local webcam via OpenCV and runs the existing YOLO11n detector and VehicleTracker '
        'with a rolling observation window (15 frames) for smooth condition estimates.'
        "</div></div>",
        unsafe_allow_html=True,
    )

    c_cam, c_start, c_stop, c_reset = st.columns([1.2, 1.3, 1.3, 1.0])
    with c_cam:
        cam_index = st.number_input(
            "Camera Index",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            disabled=session.is_running,
            help="0 is usually the built-in laptop webcam; 1+ for external USB cameras.",
        )
    with c_start:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        start_clicked = st.button(
            "▶️ Start Live Monitoring",
            type="primary",
            disabled=session.is_running,
            use_container_width=True,
        )
    with c_stop:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        st.button(
            "⏹️ Stop Monitoring",
            on_click=_stop_live_callback,
            disabled=not session.is_running,
            use_container_width=True,
        )
    with c_reset:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        if st.button("🔄 Reset", disabled=session.is_running, use_container_width=True):
            session.reset()
            st.session_state.pop("live_result", None)
            st.rerun()

    if start_clicked:
        ok, msg = session.start(camera_index=int(cam_index))
        if not ok:
            st.error(msg)
        else:
            st.success(msg)

    status_banner = st.empty()
    col_feed, col_kpis = st.columns([1.6, 1.2])
    with col_feed:
        feed_placeholder = st.empty()
    with col_kpis:
        kpi_placeholder = st.empty()

    trend_placeholder = st.empty()
    events_placeholder = st.empty()

    def _draw_live_state(frame_rgb=None) -> None:
        with status_banner.container():
            render_condition_banner(
                session.current_condition,
                f"Camera: {session.camera_status} • Rolling Avg: {session.rolling_avg:.2f}/frame • "
                f"Last Observation: {session.last_observation_time}",
            )

        if frame_rgb is not None:
            feed_placeholder.image(
                frame_rgb,
                caption=f"Live Camera {session.camera_index} | Frame {session.frames_processed}",
                use_container_width=True,
            )
        elif session.last_frame_rgb is not None:
            feed_placeholder.image(
                session.last_frame_rgb,
                caption=f"Last Observed Frame ({session.last_observation_time})",
                use_container_width=True,
            )
        else:
            feed_placeholder.info("Click **Start Live Monitoring** to stream camera frames.")

        with kpi_placeholder.container():
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                render_metric_card(
                    "Current Detected",
                    session.latest_detections,
                    "👁️",
                    f"Cars {session.latest_class_counts['car']} • Bus {session.latest_class_counts['bus']}",
                    "bg-coral",
                )
            with r1c2:
                unique_now = session.tracker.total_unique_vehicles if session.tracker else 0
                render_metric_card(
                    "Unique Vehicles",
                    unique_now,
                    "🚘",
                    f"Truck {session.latest_class_counts['truck']} • Moto {session.latest_class_counts['motorcycle']}",
                    "bg-peach",
                )
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                render_metric_card(
                    "Frames Processed",
                    session.frames_processed,
                    "🎞️",
                    f"Camera: {session.camera_status}",
                    "bg-lavender",
                )
            with r2c2:
                render_metric_card(
                    "Live Condition",
                    session.current_condition,
                    "🚦",
                    f"Rolling avg: {session.rolling_avg:.2f}/frame",
                    "bg-mint",
                )
            st.caption(
                "Note: Camera-based traffic intensity estimate from rolling detections — "
                "not an official measurement of road congestion or vehicle speed."
            )

        if session.frame_timeline:
            live_intervals = build_interval_timeline(session.frame_timeline, interval_seconds=2.0)
            if live_intervals:
                with trend_placeholder.container():
                    st.altair_chart(build_live_trend_chart(live_intervals), use_container_width=True)

        if session.events:
            with events_placeholder.container():
                st.subheader("Live Monitoring Event Timeline")
                ev_df = pd.DataFrame(list(reversed(session.events[-20:])))
                st.dataframe(ev_df, use_container_width=True, hide_index=True)

    # Render live state via st.fragment when active so UI & other tabs never freeze
    def _render_live_body() -> None:
        if session.is_running:
            step_out = session.step(conf=conf_threshold)
            if not step_out.get("ok"):
                st.error(step_out.get("error", "Camera monitoring stopped unexpectedly."))
            else:
                live_res = session.to_dashboard_result()
                if live_res is not None:
                    st.session_state["live_result"] = live_res

        _draw_live_state(session.last_frame_rgb)

    if session.is_running:
        @st.fragment(run_every=0.25)
        def _live_tick_fragment() -> None:
            _render_live_body()

        _live_tick_fragment()
    else:
        _draw_live_state(session.last_frame_rgb)


def _render_video_tab(conf_threshold: float, max_frames_val: int, force_reprocess: bool) -> None:
    mode = st.radio(
        "Select Monitoring Mode",
        options=["Recorded Video Analysis", "Live Camera Monitoring"],
        horizontal=True,
        key="video_analysis_mode",
    )

    if mode == "Live Camera Monitoring":
        _render_live_monitoring_mode(conf_threshold)
        return

    st.markdown(
        '<div class="tv-section-box">'
        '<div style="font-weight:700; font-size:1.05rem; margin-bottom:0.3rem;">Upload & Process Traffic Video</div>'
        '<div style="font-size:0.88rem; color:#5C4B4B;">'
        'Upload a traffic clip (MP4, AVI, MOV, MKV, WEBM) or test with the built-in sample video. '
        'Detection, tracking, counting, congestion analysis, and advisory run in one pass.'
        "</div></div>",
        unsafe_allow_html=True,
    )

    col_up, col_sample = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Traffic Video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Supported formats: MP4, AVI, MOV, MKV, WEBM",
        )
    with col_sample:
        use_sample = False
        if SAMPLE_VIDEO_PATH.exists():
            use_sample = st.checkbox(
                "Use sample video",
                value=(uploaded_file is None and st.session_state.get("tv_prefer_sample", False)),
                help="Use bundled vehicle_detection/sample_data/traffic.mp4",
            )
            st.session_state["tv_prefer_sample"] = use_sample

    source_ready = (uploaded_file is not None) or use_sample
    process_clicked = st.button("Process Video", type="primary", disabled=not source_ready)

    if process_clicked:
        if not source_ready:
            st.warning("Please upload a traffic video or select the sample video first.")
            return

        if uploaded_file is not None and uploaded_file.size == 0:
            st.error("The uploaded file is empty. Please choose a valid traffic video.")
            return

        cache_store = st.session_state.setdefault("tv_cache", {})
        if uploaded_file is not None:
            cache_key = ("upload", uploaded_file.name, uploaded_file.size, conf_threshold, max_frames_val)
        else:
            cache_key = ("sample", str(SAMPLE_VIDEO_PATH), SAMPLE_VIDEO_PATH.stat().st_size, conf_threshold, max_frames_val)

        if not force_reprocess and cache_key in cache_store:
            cached = cache_store[cache_key]
            if Path(cached["output_video_path"]).exists():
                st.session_state["tv_result"] = cached
                st.info("Loaded cached pipeline results for this video and settings (no duplicate processing needed).")
                return

        status_box = st.empty()
        progress_bar = st.progress(0.0)
        status_box.info("Preparing video and loading YOLO detection model...")

        try:
            input_path = _save_uploaded_video(uploaded_file) if uploaded_file is not None else SAMPLE_VIDEO_PATH

            def on_progress(done: int, total: int) -> None:
                if total > 0:
                    cap_total = min(total, max_frames_val) if max_frames_val > 0 else total
                    frac = min(1.0, done / float(max(1, cap_total)))
                    progress_bar.progress(frac)
                    status_box.info(f"Processing frame {done} / {cap_total}...")
                else:
                    status_box.info(f"Processing frame {done}...")

            result = process_traffic_video(
                video_path=input_path,
                output_dir=DEFAULT_OUTPUT_DIR,
                conf=conf_threshold,
                max_frames=(max_frames_val if max_frames_val > 0 else None),
                use_llm=False,
                progress_callback=on_progress,
            )
            progress_bar.progress(1.0)
            status_box.success(
                f"Processing complete: {result['frames_processed']} frames in {result['processing_seconds']}s."
            )
            cache_store[cache_key] = result
            st.session_state["tv_result"] = result
        except VideoError as exc:
            progress_bar.empty()
            status_box.error(f"Video error: {exc}")
        except ModelLoadError as exc:
            progress_bar.empty()
            status_box.error(f"Model loading error: {exc}")
        except Exception as exc:
            progress_bar.empty()
            status_box.error(f"Processing failed: {exc}")

    result = st.session_state.get("tv_result")
    if not result:
        return

    st.subheader("Annotated Output Video")
    video_path = Path(result["output_video_path"])
    info = result["video_info"]

    if video_path.exists() and video_path.stat().st_size > 0:
        vid_col, info_col = st.columns([2.4, 1])
        with vid_col:
            st.video(str(video_path))
        with info_col:
            render_metric_card(
                "Frames Processed",
                result["frames_processed"],
                "🎞️",
                f"Source FPS: {round(float(info.get('fps', 0)), 2)}",
                "bg-peach",
            )
            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            render_metric_card(
                "Processing Time",
                f"{result['processing_seconds']} s",
                "⚡",
                f"Resolution: {info.get('width', 0)}×{info.get('height', 0)}",
                "bg-mint",
            )
            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            with open(video_path, "rb") as vf:
                st.download_button(
                    label="⬇️ Download Annotated Video",
                    data=vf,
                    file_name=video_path.name,
                    mime="video/mp4" if video_path.suffix == ".mp4" else "video/webm",
                    use_container_width=True,
                )
    else:
        st.error(f"Annotated output video file could not be found at: {video_path}")


def _render_analytics_tab(result: dict | None) -> None:
    if not result:
        _render_empty_notice("Traffic Analytics")
        return

    analysis = result["analysis"]
    cls_counts = analysis["class_counts"]
    intervals = analysis.get("intervals", [])
    forecast = analysis.get("forecast", {})

    # Interactive category filter
    all_keys = ["car", "bus", "truck", "motorcycle"]
    selected_labels = st.multiselect(
        "Filter Vehicle Categories",
        options=[CATEGORY_LABELS[k] for k in all_keys],
        default=[CATEGORY_LABELS[k] for k in all_keys],
        help="Filter the distribution, bar chart, and timeline below by vehicle class.",
    )
    selected_keys = [k for k in all_keys if CATEGORY_LABELS[k] in selected_labels]
    if not selected_keys:
        st.warning("Select at least one vehicle category to display charts.")
        return

    filtered_total = sum(int(cls_counts.get(k, 0)) for k in selected_keys)
    col_donut, col_bar = st.columns(2)
    with col_donut:
        if filtered_total > 0:
            st.altair_chart(build_donut_chart(cls_counts, selected_keys), use_container_width=True)
        else:
            st.info("No vehicles detected for the selected categories to plot a distribution chart.")
    with col_bar:
        st.altair_chart(build_bar_chart(cls_counts, selected_keys), use_container_width=True)

    st.divider()
    if intervals:
        st.altair_chart(build_timeline_chart(intervals, selected_keys), use_container_width=True)
    else:
        st.info("Interval timeline is unavailable because no frames were recorded.")

    # Traffic Condition Summary across intervals + explanation
    st.subheader("Traffic Condition Summary")
    cond_counts = {"LOW": 0, "MODERATE": 0, "HIGH": 0}
    for item in intervals:
        cond = item.get("condition", "LOW")
        cond_counts[cond] = cond_counts.get(cond, 0) + 1

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("LOW Intervals", cond_counts["LOW"], "🟢", "< 5.0 avg vehicles/frame", "bg-mint")
    with m2:
        render_metric_card("MODERATE Intervals", cond_counts["MODERATE"], "🟡", "5.0 to < 12.0 avg/frame", "bg-butter")
    with m3:
        render_metric_card("HIGH Intervals", cond_counts["HIGH"], "🟠", ">= 12.0 avg/frame", "bg-coral")

    top_cat = analysis["most_frequent_category"]
    st.markdown(
        f"""
        <div class="tv-section-box" style="margin-top:0.85rem;">
            <b>Analysis Explanation:</b> Across <b>{analysis['frames_processed']}</b> analyzed frames,
            the tracker recorded <b>{analysis['total_unique_vehicles']}</b> unique vehicles with an average
            density of <b>{analysis['avg_vehicles_per_frame']:.2f} vehicles/frame</b>, classifying overall traffic
            as <b>{analysis['traffic_condition']}</b>. The most common vehicle type was
            <b>{top_cat['category']}</b> ({top_cat['count']} unique).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Simple Traffic Forecasting
    st.subheader("Simple Traffic Volume Forecast")
    if forecast.get("available"):
        st.altair_chart(build_forecast_chart(intervals, forecast), use_container_width=True)
        f1, f2 = st.columns(2)
        with f1:
            render_metric_card(
                "Estimated Next Interval",
                f"{forecast['estimated_avg_vehicles']:.2f} / frame",
                "🔮",
                f"{forecast['window']}",
                "bg-lavender",
            )
        with f2:
            render_metric_card(
                "Estimated Condition",
                forecast["estimated_condition"],
                "📈",
                "Statistical estimate ",
                "bg-peach",
            )
        st.caption(forecast["explanation"])
    else:
        st.info(forecast.get("reason") or "Insufficient interval data for moving-average forecasting.")


def _select_active_result(recorded_result: dict | None, section_key: str) -> tuple[dict | None, str]:
    """Let the user choose between Recorded Video and Live Camera results without mixing them."""
    live_result = st.session_state.get("live_result")
    if recorded_result and live_result:
        choice = st.radio(
            "Select Data Source",
            options=["Recorded Video Analysis", "Live Camera Monitoring"],
            horizontal=True,
            key=f"source_select_{section_key}",
        )
        return (live_result, "Live Camera Monitoring") if choice == "Live Camera Monitoring" else (recorded_result, "Recorded Video Analysis")
    if live_result:
        return live_result, "Live Camera Monitoring"
    if recorded_result:
        return recorded_result, "Recorded Video Analysis"
    return None, "None"


def _render_congestion_map_tab(result: dict | None) -> None:
    active_result, source_label = _select_active_result(result, "congestion_map")
    if not active_result:
        _render_empty_notice("Congestion Map")
        return

    analysis = active_result["analysis"]
    intervals = analysis.get("intervals", [])
    overall_zones = analysis.get("zone_stats") or {
        "ALL": {
            "zone_key": "ALL",
            "label": ZONE_LABELS["ALL"],
            "frames_analyzed": analysis.get("frames_processed", 0),
            "total_detections": active_result.get("tracking_summary", {}).get("total_frame_detections", 0),
            "avg_detections_per_frame": analysis.get("avg_vehicles_per_frame", 0.0),
            "condition": analysis.get("traffic_condition", "LOW"),
            "class_counts": analysis.get("class_counts", {}),
        }
    }
    interval_zone_map = analysis.get("interval_zone_stats", {})

    # Interval selector (Overall vs historical observation interval)
    interval_options = ["Overall Observation"] + [
        f"Interval {it['interval_index']}: {it['label']} ({it['condition']})"
        for it in intervals
    ]
    col_zone, col_interval = st.columns(2)
    with col_zone:
        available_zone_keys = [k for k in ("ALL", "ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D") if k in overall_zones]
        selected_zone = st.selectbox(
            "Select Monitored Road Zone (Camera ROI)",
            options=available_zone_keys,
            format_func=lambda k: ZONE_LABELS.get(k, k),
            key="cmap_zone_select",
        )
    with col_interval:
        selected_interval_opt = st.selectbox(
            "Select Observation Interval",
            options=interval_options,
            key="cmap_interval_select",
        )

    selected_interval_obj = None
    if selected_interval_opt == "Overall Observation" or not intervals:
        active_zone_stats = overall_zones
        interval_label = "Overall Observation"
    else:
        idx = interval_options.index(selected_interval_opt) - 1
        selected_interval_obj = intervals[idx]
        active_zone_stats = interval_zone_map.get(selected_interval_obj["interval_index"], overall_zones)
        interval_label = selected_interval_obj["label"]

    selected_stats = active_zone_stats.get(selected_zone, active_zone_stats.get("ALL", {}))
    render_condition_banner(
        selected_stats.get("condition", analysis["traffic_condition"]),
        f"Source: {source_label} • {selected_stats.get('label', 'Overall')} • "
        f"{selected_stats.get('avg_detections_per_frame', 0.0):.2f} avg detections/frame",
    )

    components.html(
        render_interactive_junction_svg(
            active_zone_stats,
            selected_zone=selected_zone,
            source_label=source_label,
            interval_label=interval_label,
        ),
        height=465,
    )

    # Selected Zone & Interval Details
    st.subheader("Selected Zone & Interval Details")
    if selected_interval_obj is not None:
        obs_ts = f"{selected_interval_obj['start_sec']}s – {selected_interval_obj['end_sec']}s"
        peak_str = str(selected_interval_obj.get("peak_vehicles", "Unavailable"))
        new_unique_str = str(selected_interval_obj.get("new_unique_vehicles", "Unavailable"))
        frames_val = selected_interval_obj.get("frames", selected_stats.get("frames_analyzed", 0))
    else:
        obs_ts = active_result.get("last_observation_time") or f"Full {source_label}"
        peak_str = (
            str(max(it["peak_vehicles"] for it in intervals))
            if intervals
            else "Unavailable"
        )
        new_unique_str = str(analysis.get("total_unique_vehicles", "Unavailable"))
        frames_val = selected_stats.get("frames_analyzed", analysis.get("frames_processed", 0))

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        render_metric_card("Traffic Condition", selected_stats.get("condition", "Unavailable"), "🚦", ZONE_LABELS.get(selected_zone, ""), "bg-coral")
    with d2:
        render_metric_card("Detections in Scope", selected_stats.get("total_detections", 0), "🚘", f"New unique (interval): {new_unique_str}", "bg-peach")
    with d3:
        render_metric_card("Avg / Frame", f"{selected_stats.get('avg_detections_per_frame', 0.0):.2f}", "📐", f"Peak frame load: {peak_str}", "bg-butter")
    with d4:
        render_metric_card("Frames Analyzed", frames_val, "🎞️", f"Time: {obs_ts}", "bg-mint")

    zone_classes = selected_stats.get("class_counts") or {}
    if zone_classes:
        st.caption(
            f"Category detections in selected ROI ({ZONE_LABELS.get(selected_zone, selected_zone)}): "
            f"Cars: {zone_classes.get('car', 0)} • Buses: {zone_classes.get('bus', 0)} • "
            f"Trucks: {zone_classes.get('truck', 0)} • Motorcycles: {zone_classes.get('motorcycle', 0)}"
        )

    # Traffic Transition History
    if intervals:
        transitions = analysis.get("transitions") or compute_transition_history(intervals)
        if transitions:
            transition_str = "  →  ".join(transitions)
            st.markdown(
                f"""
                <div class="tv-section-box" style="margin-top:0.6rem;">
                    <div style="font-weight:800; font-size:0.98rem; margin-bottom:0.25rem;">🔄 Traffic Condition Transition History ({source_label})</div>
                    <div style="font-size:1.05rem; font-weight:800; color:#C44D34;">{transition_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.altair_chart(build_interval_heatmap(intervals), use_container_width=True)

        with st.expander("Inspect Interval Density & Transition Table", expanded=False):
            df_intervals = pd.DataFrame(intervals)[
                ["interval_index", "label", "frames", "avg_vehicles", "peak_vehicles", "new_unique_vehicles", "condition"]
            ].rename(
                columns={
                    "interval_index": "#",
                    "label": "Interval",
                    "frames": "Frames",
                    "avg_vehicles": "Avg Detections / Frame",
                    "peak_vehicles": "Peak Frame Load",
                    "new_unique_vehicles": "New Unique Vehicles",
                    "condition": "Condition",
                }
            )
            st.dataframe(df_intervals, use_container_width=True, hide_index=True)


def _render_advisory_tab(result: dict | None) -> None:
    active_result, source_label = _select_active_result(result, "advisory")
    if active_result:
        advisory = active_result["advisory"]
        analysis = active_result["analysis"]

        if advisory["status"] != "success":
            st.error(f"Could not generate advisory: {advisory.get('note', 'Unknown error')}")
        else:
            render_condition_banner(
                analysis.get("live_condition") or analysis["traffic_condition"],
                f"Source: {source_label} • Advisory Priority: {advisory['priority']} • Based on actual counts",
            )

            c_obs, c_adv = st.columns(2)
            with c_obs:
                st.markdown(
                    f"""
                    <div class="tv-section-box" style="background:linear-gradient(135deg,#FFF9F0,#FFE9DC); min-height:155px;">
                        <div style="font-weight:800; font-size:1rem; margin-bottom:0.45rem;">📋 Traffic Observation</div>
                        <div style="font-size:0.95rem; line-height:1.55;">{advisory['traffic_observation']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_adv:
                st.markdown(
                    f"""
                    <div class="tv-section-box" style="background:linear-gradient(135deg,#F9F5FF,#ECE2FF); min-height:155px;">
                        <div style="font-weight:800; font-size:1rem; margin-bottom:0.45rem;">🚦 Authority Advisory</div>
                        <div style="font-size:0.95rem; line-height:1.55;">{advisory['advisory']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            actions = advisory.get("recommended_actions") or []
            if actions:
                actions_html = "".join(f"<li style='margin-bottom:0.4rem;'>{a}</li>" for a in actions)
                st.markdown(
                    f"""
                    <div class="tv-section-box" style="background:linear-gradient(135deg,#F4FCF8,#E1F7EC);">
                        <div style="font-weight:800; font-size:1rem; margin-bottom:0.5rem;">✅ Recommended Actions (for Human Review)</div>
                        <ul style="margin:0; padding-left:1.25rem; font-size:0.94rem; line-height:1.5;">
                            {actions_html}
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption(
                "Advisory generated via Member 5's rule-based fallback engine. "
                "Suggestions are for human traffic authorities only."
            )
    else:
        _render_empty_notice("Traffic Advisory")

    # ---- Gemini AI Traffic Chatbot ----
    st.divider()
    st.subheader("🤖 Gemini AI Traffic Chatbot")
    st.caption(
        f"Ask questions about the active traffic data ({source_label}). "
        "Requires `GEMINI_API_KEY` in `.env` or environment variables."
    )

    chat_history = st.session_state.setdefault("tv_chat_history", [])
    ctx = build_chatbot_context(active_result, source_label=source_label)

    # Four predefined question buttons
    st.markdown("**Quick Questions**")
    q_cols = st.columns(2)
    triggered_question = None
    for idx, q_text in enumerate(PREDEFINED_QUESTIONS):
        with q_cols[idx % 2]:
            if st.button(q_text, key=f"preset_q_{idx}", use_container_width=True):
                triggered_question = q_text

    # Custom question input + Send + Clear buttons
    custom_col, send_col, clear_col = st.columns([4, 1, 1])
    with custom_col:
        custom_q = st.text_input(
            "Ask a traffic question",
            placeholder="e.g., How many buses were detected or what happened during the peak interval?",
            label_visibility="collapsed",
            key="chatbot_custom_input",
        )
    with send_col:
        send_clicked = st.button("Send", type="primary", key="chatbot_send_btn", use_container_width=True)
    with clear_col:
        if st.button("Clear", key="chatbot_clear_btn", use_container_width=True):
            st.session_state["tv_chat_history"] = []
            st.rerun()

    pending_question = triggered_question or (custom_q.strip() if send_clicked and custom_q.strip() else None)
    if pending_question:
        chat_history.append({"role": "user", "content": pending_question})
        with st.spinner("Consulting Gemini AI with TrafficVision data..."):
            reply = ask_traffic_chatbot(pending_question, ctx, history=chat_history[:-1])
        chat_history.append(
            {
                "role": "assistant",
                "content": reply["answer"],
                "ok": reply["ok"],
                "status_code": reply.get("status_code"),
                "error": reply.get("error"),
            }
        )

    if chat_history:
        for msg in chat_history:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and not msg.get("ok", True):
                    st.error(msg["content"])
                else:
                    st.write(msg["content"])
    else:
        st.info("Click one of the quick questions above or type your own TrafficVision question.")


def _render_reports_tab(result: dict | None) -> None:
    if not result:
        _render_empty_notice("Reports")
        return

    analysis = result["analysis"]
    info = result["video_info"]
    cls_counts = analysis["class_counts"]

    st.markdown(
        f"""
        <div class="tv-section-box">
            <div style="font-weight:800; font-size:1.05rem; margin-bottom:0.5rem;">📄 Export Actual Pipeline Reports</div>
            <div style="font-size:0.92rem; color:#4A3B3B;">
                <b>Video:</b> {Path(info.get('path', 'video')).name} ({info.get('width', 0)}×{info.get('height', 0)}, {round(float(info.get('fps', 0)), 2)} fps) &nbsp;|&nbsp;
                <b>Frames:</b> {result['frames_processed']} &nbsp;|&nbsp;
                <b>Unique Vehicles:</b> {analysis['total_unique_vehicles']} &nbsp;|&nbsp;
                <b>Condition:</b> {analysis['traffic_condition']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    csv_data = build_csv_report(result)
    json_data = build_json_report(result)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇️ Download CSV Vehicle-Count Report",
            data=csv_data,
            file_name="trafficvision_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="⬇️ Download JSON Analysis Report",
            data=json_data,
            file_name="trafficvision_report.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("Category Summary Table")
    summary_df = pd.DataFrame(
        [
            {"Vehicle Category": CATEGORY_LABELS[k], "Unique Count": int(cls_counts.get(k, 0))}
            for k in ("car", "bus", "truck", "motorcycle")
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with st.expander("Preview JSON Report", expanded=False):
        st.code(json_data, language="json")


def main() -> None:
    st.set_page_config(page_title="TrafficVision Dashboard", page_icon="🚦", layout="wide")
    inject_custom_css()

    st.markdown(
        """
        <div class="tv-hero">
            <div class="tv-hero-badge">Intelligent Traffic Monitoring System</div>
            <h1>TrafficVision Dashboard</h1>
            <p>End-to-end YOLO vehicle detection, multi-frame tracking, congestion mapping, moving-average forecasting, and traffic advisory.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    result = st.session_state.get("tv_result")
    conf_threshold, max_frames_val, force_reprocess = _render_sidebar(result)

    tab_overview, tab_video, tab_analytics, tab_map, tab_advisory, tab_reports = st.tabs(
        [
            "🏠 Overview",
            "🎬 Video Analysis",
            "📊 Traffic Analytics",
            "🗺️ Congestion Map",
            "🚦 Traffic Advisory",
            "📄 Reports",
        ]
    )

    with tab_overview:
        _render_overview_tab(st.session_state.get("tv_result"))

    with tab_video:
        _render_video_tab(conf_threshold, max_frames_val, force_reprocess)

    with tab_analytics:
        _render_analytics_tab(st.session_state.get("tv_result"))

    with tab_map:
        _render_congestion_map_tab(st.session_state.get("tv_result"))

    with tab_advisory:
        _render_advisory_tab(st.session_state.get("tv_result"))

    with tab_reports:
        _render_reports_tab(st.session_state.get("tv_result"))


if __name__ == "__main__":
    main()
