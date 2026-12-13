"""NetPredict - Intelligent Network Congestion Prediction & Management System."""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from netpredict import __app_name__, __subtitle__
from netpredict.config import (
    CLASS_LABELS,
    CORE_FEATURES,
    DATASET_PATH,
    FEATURE_BOUNDS,
    FEATURE_DISPLAY_NAMES,
    NOC_COLORS,
    PREDICTION_HORIZON_MINUTES,
    RISK_COLORS,
    SAMPLE_UPLOAD_PATH,
)
from netpredict.congestion_manager import (
    ManagementPolicy,
    simulate_congestion_management,
)
from netpredict.ml_pipeline import (
    load_model_bundle,
    predict_congestion,
    train_and_evaluate_model,
)
from netpredict.network_monitor import (
    SIMULATION_PROFILES,
    capture_scapy_summary,
    collect_psutil_snapshot,
    generate_simulated_snapshot,
    get_scapy_status,
    list_network_interfaces,
)
from netpredict.reporting import (
    append_prediction_records,
    append_telemetry_record,
    extract_congestion_events,
    load_historical_dataset,
    load_prediction_history,
    load_telemetry_history,
)
from netpredict.ui_components import (
    build_before_after_chart,
    build_confusion_matrix_plotly,
    build_feature_drivers_chart,
    build_matplotlib_diagnostics_figure,
    build_multi_metric_monitor_chart,
    build_probability_gauge,
    build_utilization_trend_chart,
    format_source_label,
    inject_noc_css,
    render_monitoring_mode_card,
    render_noc_card,
    risk_badge_html,
    source_badge_html,
)

PARAM_HELP = {
    "bandwidth": "Maximum data-carrying capacity of your network connection.",
    "throughput": "Amount of data currently being transferred.",
    "utilization": "Percentage of available network capacity currently being used.",
    "latency": "Time taken for a request to travel to a destination and receive a response.",
    "jitter": "Variation in network response time.",
    "packet_loss": "Percentage of data packets that fail to reach their destination.",
    "packet_rate": "Number of data packets transferred each second.",
    "connected_network": "The Wi-Fi or Ethernet connection currently active on your device.",
    "test_destination": "A reliable internet address used to measure response time (default: 8.8.8.8).",
    "backup_capacity": "Used only if your device does not report a link speed (for example, on virtual adapters).",
}

st.set_page_config(
    page_title="NetPredict | Intelligent Network Congestion Prediction & Management",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_noc_css()


@st.cache_resource(show_spinner="Loading trained ML model...")
def get_cached_model() -> tuple[dict[str, Any], dict[str, Any]]:
    return load_model_bundle()


@st.cache_data(show_spinner="Loading historical network dataset...")
def get_cached_dataset() -> pd.DataFrame:
    return load_historical_dataset()


def _init_session_state() -> None:
    if "psutil_prev_sample" not in st.session_state:
        st.session_state.psutil_prev_sample = None

    if "active_snapshot" not in st.session_state:
        snap, next_sample = collect_psutil_snapshot(
            prev_sample=None,
            nominal_fallback_bw_mbps=1000.0,
            probe_host="8.8.8.8",
            probe_port=53,
        )
        st.session_state.psutil_prev_sample = next_sample
        st.session_state.active_snapshot = snap.to_dict()

    if "monitor_buffer" not in st.session_state:
        st.session_state.monitor_buffer = [st.session_state.active_snapshot]

    if "sim_step" not in st.session_state:
        st.session_state.sim_step = 0

    if "monitor_mode" not in st.session_state:
        st.session_state.monitor_mode = "Monitor My Network"

    if "last_prediction_bundle" not in st.session_state:
        st.session_state.last_prediction_bundle = None

    if "mgmt_input_metrics" not in st.session_state:
        snap = st.session_state.active_snapshot
        st.session_state.mgmt_input_metrics = {
            "bandwidth_mbps": float(snap["bandwidth_mbps"]),
            "throughput_mbps": float(snap["throughput_mbps"]),
            "utilization_pct": float(snap["utilization_pct"]),
            "latency_ms": float(snap["latency_ms"]),
            "packet_loss_pct": float(snap["packet_loss_pct"]),
            "jitter_ms": float(snap["jitter_ms"]),
            "packet_rate_pps": int(snap["packet_rate_pps"]),
        }

    if "recent_activity" not in st.session_state:
        friendly_src = format_source_label(st.session_state.active_snapshot["source_mode"])
        st.session_state.recent_activity = [
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "module": "System",
                "detail": f"Initialized with {friendly_src}",
            }
        ]


def _log_activity(module: str, detail: str) -> None:
    st.session_state.recent_activity.insert(
        0,
        {"time": datetime.now().strftime("%H:%M:%S"), "module": module, "detail": detail},
    )
    st.session_state.recent_activity = st.session_state.recent_activity[:25]


def _predict_single_snapshot(
    snap_dict: dict[str, Any],
    bundle: dict[str, Any],
    hist_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row_df = pd.DataFrame(
        [
            {
                "timestamp": snap_dict.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                "bandwidth_mbps": snap_dict["bandwidth_mbps"],
                "throughput_mbps": snap_dict["throughput_mbps"],
                "utilization_pct": snap_dict["utilization_pct"],
                "latency_ms": snap_dict["latency_ms"],
                "packet_loss_pct": snap_dict["packet_loss_pct"],
                "jitter_ms": snap_dict["jitter_ms"],
                "packet_rate_pps": snap_dict["packet_rate_pps"],
            }
        ]
    )
    pred_df, explanations, val_res = predict_congestion(row_df, bundle=bundle, historical_context_df=hist_df)
    if not val_res.is_valid or pred_df.empty:
        return {}, {}
    return pred_df.iloc[0].to_dict(), explanations[0]


def _render_prediction_detail_panel(
    pred_row: dict[str, Any],
    explanation: dict[str, Any],
    source_label: str,
) -> None:
    """Reusable detailed display of prediction outputs, probabilities, drivers, and recommendations."""
    cat = explanation["predicted_category"]
    probs = explanation["probabilities"]
    elevated = explanation["elevated_risk_prob_pct"]

    st.markdown(
        f"""
        <div class="noc-card" style="border-left: 4px solid {RISK_COLORS.get(cat, '#00B4D8')};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <span class="noc-card-label">5-Minute Congestion Forecast ({explanation['prediction_horizon']} Ahead)</span><br/>
                    <span style="font-size:1.3rem; font-weight:700;">{cat}</span>
                    &nbsp;&nbsp;{risk_badge_html(cat)}
                    &nbsp;{source_badge_html(source_label)}
                </div>
                <div style="text-align:right;">
                    <span class="noc-card-label">Predicted Likelihood by Risk Level</span><br/>
                    <span style="font-family:'JetBrains Mono', monospace; font-size:0.95rem;">
                        Normal: {probs['Normal']:.1f}% &nbsp;|&nbsp;
                        Moderate: {probs['Moderate Risk']:.1f}% &nbsp;|&nbsp;
                        High: {probs['High Risk']:.1f}%
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_g, col_d = st.columns([1, 1.5])
    with col_g:
        st.plotly_chart(build_probability_gauge(elevated, cat), width="stretch")
    with col_d:
        st.plotly_chart(build_feature_drivers_chart(explanation["drivers"]), width="stretch")

    st.markdown("#### Input Network Details")
    param_df = pd.DataFrame(
        [
            {
                "Available Network Capacity (Mbps)": pred_row["bandwidth_mbps"],
                "Actual Data Transfer Speed (Mbps)": pred_row["throughput_mbps"],
                "Network Usage (%)": pred_row["utilization_pct"],
                "Response Time (Latency) (ms)": pred_row["latency_ms"],
                "Lost Data Packets (%)": pred_row["packet_loss_pct"],
                "Delay Variation (Jitter) (ms)": pred_row["jitter_ms"],
                "Packets Transferred Per Second (packets/sec)": pred_row["packet_rate_pps"],
            }
        ]
    )
    st.dataframe(param_df, width="stretch", hide_index=True)

    st.markdown("#### Why the Model Made This Prediction")
    drivers_df = pd.DataFrame(explanation["drivers"])
    if not drivers_df.empty:
        drivers_df = drivers_df[["display_name", "value", "baseline", "importance", "impact_score", "status"]]
        drivers_df.columns = [
            "Network Measurement",
            "Current Value",
            "Healthy Reference",
            "Model Weight",
            "Impact Score",
            "Status",
        ]
        st.dataframe(drivers_df, width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="noc-banner-info">
            <strong>Recommended Action:</strong> {explanation['recommended_action']}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_page(bundle: dict[str, Any], metadata: dict[str, Any], hist_df: pd.DataFrame) -> None:
    snap = st.session_state.active_snapshot
    buffer_df = pd.DataFrame(st.session_state.monitor_buffer)
    friendly_src = format_source_label(snap["source_mode"])

    st.caption(
        "At-a-glance health summary of your network connection, current data usage, and congestion risk over the next 5 minutes."
    )

    top_l, top_r = st.columns([3, 1.4])
    with top_l:
        st.markdown(
            f"Data Source: {source_badge_html(snap['source_mode'])} "
            f"&nbsp; Connected Network: `{snap['interface_name']}` &nbsp;|&nbsp; Updated: `{snap['timestamp']}`",
            unsafe_allow_html=True,
        )
    with top_r:
        if st.button("Check My Network Now (Live)", width="stretch"):
            new_snap, next_s = collect_psutil_snapshot(
                interface_name=snap["interface_name"] if "Actual" in snap["source_mode"] else None,
                prev_sample=st.session_state.psutil_prev_sample,
            )
            st.session_state.psutil_prev_sample = next_s
            st.session_state.active_snapshot = new_snap.to_dict()
            st.session_state.monitor_buffer.append(st.session_state.active_snapshot)
            st.session_state.monitor_buffer = st.session_state.monitor_buffer[-60:]
            _log_activity("Overview", f"Checked live device network ({new_snap.utilization_pct:.1f}% usage)")
            st.rerun()

    # Run ML prediction on active snapshot using monitor buffer context if >1 row
    ctx_df = buffer_df.iloc[:-1] if len(buffer_df) > 1 else None
    pred_row, explanation = _predict_single_snapshot(snap, bundle, hist_df=ctx_df)
    pred_cat = explanation.get("predicted_category", "Normal")
    elevated_prob = explanation.get("elevated_risk_prob_pct", 0.0)

    # Current operational status classification
    util = float(snap["utilization_pct"])
    if util >= 83.0 or float(snap["packet_loss_pct"]) >= 2.2 or float(snap["latency_ms"]) >= 95.0:
        current_state = "High Risk"
    elif util >= 66.0 or float(snap["packet_loss_pct"]) >= 0.75 or float(snap["latency_ms"]) >= 48.0:
        current_state = "Moderate Risk"
    else:
        current_state = "Normal"

    # Row 1 KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_noc_card(
            "Current Network Status",
            current_state,
            f"Data Source: {friendly_src}",
            accent_color=RISK_COLORS.get(current_state),
        )
    with c2:
        render_noc_card(
            "Available Network Capacity (Bandwidth)",
            f"{snap['bandwidth_mbps']:.1f} Mbps",
            "Maximum capacity of your network connection",
            accent_color=NOC_COLORS["accent_blue"],
        )
    with c3:
        render_noc_card(
            "Network Usage",
            f"{snap['utilization_pct']:.2f}%",
            "Percentage of network capacity currently used",
            accent_color=NOC_COLORS["accent_teal"],
        )
    with c4:
        render_noc_card(
            "Actual Data Transfer Speed (Throughput)",
            f"{snap['throughput_mbps']:.2f} Mbps",
            "Amount of data currently being transferred",
            accent_color=NOC_COLORS["accent_cyan"],
        )

    # Row 2 KPI cards
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_noc_card(
            "Response Time (Latency)",
            f"{snap['latency_ms']:.2f} ms",
            f"Delay Variation (Jitter): {snap['jitter_ms']:.2f} ms",
            accent_color=NOC_COLORS["accent_cyan"],
        )
    with c6:
        render_noc_card(
            "Lost Data Packets (Packet Loss)",
            f"{snap['packet_loss_pct']:.3f}%",
            "Data packets that failed to reach destination",
            accent_color=NOC_COLORS["status_moderate"] if snap["packet_loss_pct"] >= 0.75 else NOC_COLORS["accent_teal"],
        )
    with c7:
        render_noc_card(
            "Packets Transferred Per Second",
            f"{snap['packet_rate_pps']:,} packets/sec",
            f"Connected Network: {snap['interface_name']}",
            accent_color=NOC_COLORS["accent_blue"],
        )
    with c8:
        render_noc_card(
            "5-Minute Congestion Risk",
            f"{pred_cat} ({elevated_prob:.1f}%)",
            f"ML forecast for the next {PREDICTION_HORIZON_MINUTES} minutes",
            accent_color=RISK_COLORS.get(pred_cat),
        )

    # Trend Graph + Recent Alerts
    g_col, a_col = st.columns([1.65, 1.0])
    with g_col:
        trend_source = st.radio(
            "Network Usage History View",
            options=["Saved Historical Traffic (Last 3 Hours)", "Current Session Measurements"],
            horizontal=True,
        )
        if trend_source.startswith("Saved") and not hist_df.empty:
            chart_df = hist_df.tail(180)
            st.plotly_chart(
                build_utilization_trend_chart(chart_df, "Network Usage Trend (Last 3 Hours)"),
                width="stretch",
            )
        else:
            st.plotly_chart(
                build_utilization_trend_chart(buffer_df, "Current Session Network Usage Trend"),
                width="stretch",
            )

    with a_col:
        st.markdown("#### Recent Alerts & Activity")
        events_df = extract_congestion_events(hist_df, max_events=8)
        if not events_df.empty:
            st.caption("Recent Congestion Warnings (Historical Data)")
            status_col = "target_congestion_5m" if "target_congestion_5m" in events_df.columns else "current_congestion_state"
            disp_events = events_df[["timestamp", "utilization_pct", "latency_ms", status_col]].copy()
            disp_events.columns = ["Time", "Usage %", "Response (ms)", "5-Min Risk"]
            st.dataframe(disp_events, width="stretch", height=185, hide_index=True)

        st.caption("Your Recent Actions")
        act_df = pd.DataFrame(st.session_state.recent_activity[:6])
        st.dataframe(act_df, width="stretch", height=150, hide_index=True)


def render_monitoring_page(bundle: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="noc-banner-info">
            Choose how you want to check your network. You can monitor your own connection,
            explore sample network conditions, or enter network details manually.
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode_defs = [
        {
            "key": "Monitor My Network",
            "desc": "Automatically collect network information from your currently connected Wi-Fi or Ethernet connection.",
            "source": "Live Data from Your Device",
            "tech": "Uses Psutil and TCP response-time checks.",
            "icon": "wifi",
            "next_step": (
                "What happens next: Select your Wi-Fi or Ethernet connection below and click "
                "'Check My Network Now' to measure live data speed, network usage, and response time."
            ),
        },
        {
            "key": "Try Sample Network Conditions",
            "desc": "Explore how the application behaves under normal, moderate, and heavy network traffic using sample data.",
            "source": "Sample Data",
            "tech": "Uses simulated network traffic.",
            "icon": "flask",
            "next_step": (
                "What happens next: Pick a sample traffic scenario below and click 'Load Next Sample' "
                "or 'Run 8-Step Sample' to see how network usage, response time, and packet loss respond."
            ),
        },
        {
            "key": "Enter Network Details Manually",
            "desc": "Enter your own network values to check the possibility of congestion.",
            "source": "User-Entered Data",
            "tech": "Uses manually entered parameters.",
            "icon": "sliders",
            "next_step": (
                "What happens next: Enter your network values in the form below and click "
                "'Save Entered Values' to inspect them or run a 5-minute congestion prediction."
            ),
        },
    ]

    card_cols = st.columns(3)
    for col, m in zip(card_cols, mode_defs):
        with col:
            is_sel = st.session_state.monitor_mode == m["key"]
            render_monitoring_mode_card(
                title=m["key"],
                description=m["desc"],
                source_label=m["source"],
                tech_caption=m["tech"],
                icon_key=m["icon"],
                is_selected=is_sel,
            )
            btn_label = f"Active: {m['key']}" if is_sel else f"Select: {m['key']}"
            if st.button(
                btn_label,
                key=f"select_mode_{m['icon']}",
                type="primary" if is_sel else "secondary",
                width="stretch",
            ):
                st.session_state.monitor_mode = m["key"]
                st.rerun()

    mode = st.session_state.monitor_mode
    active_meta = next(m for m in mode_defs if m["key"] == mode)
    st.markdown(
        f"""
        <div class="noc-card" style="border-left: 3px solid {NOC_COLORS['accent_cyan']}; padding: 10px 14px;">
            <span style="font-size:0.86rem; color:{NOC_COLORS['text_primary']};">{active_meta['next_step']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if mode == "Monitor My Network":
        interfaces = list_network_interfaces()
        iface_names = [i["name"] for i in interfaces]
        if not iface_names:
            st.error("No active Wi-Fi or Ethernet connection was detected on this device.")
            return

        col1, col2, col3 = st.columns([1.4, 1.0, 1.0])
        with col1:
            selected_iface = st.selectbox(
                "Connected Network",
                options=iface_names,
                help=PARAM_HELP["connected_network"],
            )
        with col2:
            probe_host = st.text_input(
                "Network Test Destination",
                value="8.8.8.8",
                help=PARAM_HELP["test_destination"],
            )
        with col3:
            fallback_bw = st.number_input(
                "Backup Network Capacity (Mbps)",
                min_value=10.0,
                max_value=100000.0,
                value=1000.0,
                help=PARAM_HELP["backup_capacity"],
            )

        b1, b2, b3 = st.columns([1.1, 1, 1.3])
        with b1:
            capture_now = st.button("Check My Network Now", type="primary", width="stretch")
        with b2:
            auto_stream = st.checkbox(
                "Auto-Check 5 Times",
                value=False,
                help="Takes 5 live readings in a row to show changing traffic.",
            )
        with b3:
            log_to_csv = st.checkbox("Save Readings to History (CSV)", value=True)

        if capture_now or auto_stream:
            ticks = 5 if auto_stream else 1
            for t_idx in range(ticks):
                snap, next_s = collect_psutil_snapshot(
                    interface_name=selected_iface,
                    prev_sample=st.session_state.psutil_prev_sample,
                    nominal_fallback_bw_mbps=fallback_bw,
                    probe_host=probe_host.strip() or "8.8.8.8",
                    probe_port=53,
                )
                st.session_state.psutil_prev_sample = next_s
                st.session_state.active_snapshot = snap.to_dict()
                st.session_state.monitor_buffer.append(st.session_state.active_snapshot)
                st.session_state.monitor_buffer = st.session_state.monitor_buffer[-60:]
                if log_to_csv:
                    append_telemetry_record(snap.to_feature_dict() | {"source_mode": snap.source_mode})
                _log_activity("Monitoring", f"Live check on {selected_iface}: {snap.throughput_mbps:.2f} Mbps")
                if auto_stream and t_idx < ticks - 1:
                    time.sleep(0.8)
            if auto_stream:
                st.info("Finished 5 live network checks.")

        with st.expander("Optional Advanced Packet Check (Scapy)"):
            scapy_info = get_scapy_status()
            st.write(scapy_info["message"])
            if scapy_info["available"] and st.button("Run Optional 15-Packet Inspection"):
                res = capture_scapy_summary(packet_count=15, timeout_s=2)
                if res.get("ok"):
                    st.json(res)
                else:
                    st.warning(res.get("error", "Packet inspection failed."))

        with st.expander("All Detected Network Adapters on This Device"):
            st.dataframe(pd.DataFrame(interfaces), width="stretch", hide_index=True)

    elif mode == "Try Sample Network Conditions":
        st.markdown(
            """
            <div class="noc-banner-warn">
                <strong>Sample Mode Notice:</strong> Values generated here are sample network data for learning
                and demonstration—they do not reflect your real Wi-Fi or Ethernet traffic.
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1.5, 1.5])
        with c1:
            profile = st.selectbox(
                "Sample Traffic Scenario",
                options=SIMULATION_PROFILES,
                help="Pick a normal, rising, spike, slowed-link, or recovery traffic pattern.",
            )
        with c2:
            st.write("")
            st.write("")
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                step_btn = st.button("Load Next Sample (+1)", type="primary", width="stretch")
            with s_col2:
                burst_btn = st.button("Run 8-Step Sample", width="stretch")

        if step_btn or burst_btn:
            steps = 8 if burst_btn else 1
            for _ in range(steps):
                snap = generate_simulated_snapshot(profile=profile, step_index=st.session_state.sim_step)
                st.session_state.sim_step += 1
                st.session_state.active_snapshot = snap.to_dict()
                st.session_state.monitor_buffer.append(st.session_state.active_snapshot)
                st.session_state.monitor_buffer = st.session_state.monitor_buffer[-60:]
                append_telemetry_record(snap.to_feature_dict() | {"source_mode": snap.source_mode})
            _log_activity("Monitoring", f"Generated {steps} sample reading(s) ({profile})")

    else:  # Enter Network Details Manually
        st.caption("Adjust the numbers below to match your scenario, then click 'Save Entered Values'.")
        with st.form("manual_monitor_form"):
            m1, m2, m3, m4 = st.columns(4)
            bw = m1.number_input(
                "Available Network Capacity (Mbps)",
                1.0,
                100000.0,
                1000.0,
                step=50.0,
                help=PARAM_HELP["bandwidth"],
            )
            tp = m2.number_input(
                "Actual Data Transfer Speed (Mbps)",
                0.0,
                100000.0,
                680.0,
                step=20.0,
                help=PARAM_HELP["throughput"],
            )
            util = m3.number_input(
                "Network Usage (%)",
                0.0,
                100.0,
                min(100.0, round((tp / bw) * 100.0, 2)),
                step=1.0,
                help=PARAM_HELP["utilization"],
            )
            lat = m4.number_input(
                "Response Time (Latency) (ms)",
                0.1,
                5000.0,
                42.0,
                step=2.0,
                help=PARAM_HELP["latency"],
            )

            m5, m6, m7 = st.columns(3)
            loss = m5.number_input(
                "Lost Data Packets (Packet Loss) (%)",
                0.0,
                100.0,
                0.85,
                step=0.05,
                format="%.3f",
                help=PARAM_HELP["packet_loss"],
            )
            jit = m6.number_input(
                "Delay Variation (Jitter) (ms)",
                0.0,
                2000.0,
                8.5,
                step=0.5,
                help=PARAM_HELP["jitter"],
            )
            pps = m7.number_input(
                "Packets Transferred Per Second (packets/sec)",
                0,
                2000000,
                75000,
                step=1000,
                help=PARAM_HELP["packet_rate"],
            )

            submitted = st.form_submit_button("Save Entered Values", type="primary")
            if submitted:
                snap_dict = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "source_mode": "Manual",
                    "interface_name": "user-entered-values",
                    "bandwidth_mbps": float(bw),
                    "throughput_mbps": float(tp),
                    "utilization_pct": float(util),
                    "latency_ms": float(lat),
                    "packet_loss_pct": float(loss),
                    "jitter_ms": float(jit),
                    "packet_rate_pps": int(pps),
                    "measurement_notes": {
                        "bandwidth": "User-Entered Data (manual input)",
                        "throughput_and_packets": "User-Entered Data (manual input)",
                        "latency_and_jitter": "User-Entered Data (manual input)",
                        "packet_loss": "User-Entered Data (manual input)",
                    },
                }
                st.session_state.active_snapshot = snap_dict
                st.session_state.monitor_buffer.append(snap_dict)
                st.session_state.monitor_buffer = st.session_state.monitor_buffer[-60:]
                append_telemetry_record(
                    {k: snap_dict[k] for k in ["timestamp"] + CORE_FEATURES} | {"source_mode": "Manual"}
                )
                _log_activity("Monitoring", f"Saved user-entered network details ({util:.1f}% usage)")

    # Display Active Snapshot & Provenance
    snap = st.session_state.active_snapshot
    st.markdown("### Current Network Measurements")
    st.markdown(
        f"Data Source: {source_badge_html(snap['source_mode'])} &nbsp; "
        f"Connected Network: `{snap['interface_name']}` &nbsp;|&nbsp; Updated: `{snap['timestamp']}`",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Network Capacity", f"{snap['bandwidth_mbps']:.1f} Mbps", help=PARAM_HELP["bandwidth"])
    k2.metric("Transfer Speed", f"{snap['throughput_mbps']:.2f} Mbps", help=PARAM_HELP["throughput"])
    k3.metric("Network Usage", f"{snap['utilization_pct']:.2f}%", help=PARAM_HELP["utilization"])
    k4.metric("Response Time", f"{snap['latency_ms']:.2f} ms", help=PARAM_HELP["latency"])
    k5.metric("Lost Packets", f"{snap['packet_loss_pct']:.3f}%", help=PARAM_HELP["packet_loss"])
    k6.metric("Packets / Sec", f"{snap['packet_rate_pps']:,} packets/sec", help=PARAM_HELP["packet_rate"])

    notes = snap.get("measurement_notes", {})
    if notes:
        note_labels = {
            "bandwidth": "Available Network Capacity (Bandwidth)",
            "throughput_and_packets": "Data Transfer Speed & Packets/Sec",
            "latency_and_jitter": "Response Time (Latency) & Delay Variation (Jitter)",
            "packet_loss": "Lost Data Packets (Packet Loss)",
        }
        prov_df = pd.DataFrame(
            [
                {
                    "Measurement": note_labels.get(k, k.replace("_", " ").title()),
                    "Where This Value Comes From": (
                        v.replace("ACTUAL", "Live Data from Your Device")
                        .replace("SIMULATED", "Sample Data")
                        .replace("MANUAL", "User-Entered Data")
                    ),
                }
                for k, v in notes.items()
            ]
        )
        st.dataframe(prov_df, width="stretch", hide_index=True)

    # Changing measurements chart
    buf_df = pd.DataFrame(st.session_state.monitor_buffer)
    st.plotly_chart(build_multi_metric_monitor_chart(buf_df), width="stretch")

    act_c1, act_c2 = st.columns(2)
    with act_c1:
        if st.button("Test Relief Options in Congestion Management", width="stretch"):
            st.session_state.mgmt_input_metrics = {
                "bandwidth_mbps": float(snap["bandwidth_mbps"]),
                "throughput_mbps": float(snap["throughput_mbps"]),
                "utilization_pct": float(snap["utilization_pct"]),
                "latency_ms": float(snap["latency_ms"]),
                "packet_loss_pct": float(snap["packet_loss_pct"]),
                "jitter_ms": float(snap["jitter_ms"]),
                "packet_rate_pps": int(snap["packet_rate_pps"]),
            }
            st.success("Copied current measurements to Congestion Management. Open 'Congestion Management' from the sidebar.")
    with act_c2:
        if st.button("Predict Next 5 Minutes Using These Values", width="stretch"):
            ctx_df = buf_df.iloc[:-1] if len(buf_df) > 1 else None
            pred_row, explanation = _predict_single_snapshot(snap, bundle, hist_df=ctx_df)
            if pred_row:
                append_prediction_records(pd.DataFrame([pred_row]), input_source=snap["source_mode"])
                _render_prediction_detail_panel(pred_row, explanation, snap["source_mode"])


def render_prediction_page(bundle: dict[str, Any], metadata: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="noc-banner-info">
            <strong>5-Minute Congestion Forecaster:</strong> Predict whether your network is likely to stay
            <strong>Normal</strong>, reach <strong>Moderate Risk</strong>, or hit <strong>High Risk</strong>
            in the next <strong>+{metadata['prediction_horizon_minutes']} minutes</strong>.
            &nbsp;|&nbsp; Tested Accuracy: <strong>{metadata['metrics']['accuracy'] * 100:.2f}%</strong>
            (Weighted F1: {metadata['metrics']['f1_weighted'] * 100:.2f}%)
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_manual, tab_csv, tab_live = st.tabs(
        [
            "1. Enter Network Details Manually",
            "2. Upload a CSV File",
            "3. Use Live or Sample Monitoring Data",
        ]
    )

    # TAB 1: Manual Entry
    with tab_manual:
        st.caption(
            "Step 1: Pick a quick example or type your own network measurements below. "
            "Step 2: Click 'Predict Next 5 Minutes' to see the forecast and why it was chosen. "
            "(Leave any box blank to test automatic missing-value handling.)"
        )
        col_preset, _ = st.columns([1.3, 2])
        with col_preset:
            preset = st.selectbox(
                "Load Example Network Condition",
                options=[
                    "Custom",
                    "Healthy Connection (30% Usage)",
                    "Getting Busy (73% Usage)",
                    "Heavy Congestion (91% Usage)",
                ],
            )
        defaults = {
            "Custom": (1000.0, 520.0, 52.0, 26.0, 0.25, 4.5, 58000),
            "Healthy Connection (30% Usage)": (1000.0, 300.0, 30.0, 16.5, 0.05, 2.1, 34000),
            "Getting Busy (73% Usage)": (1000.0, 730.0, 73.0, 46.0, 0.92, 11.5, 86000),
            "Heavy Congestion (91% Usage)": (1000.0, 910.0, 91.0, 128.0, 3.60, 28.0, 125000),
        }[preset]

        with st.form("manual_pred_form"):
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            bw_str = r1c1.text_input(
                "Available Network Capacity (Mbps)",
                value=str(defaults[0]),
                help=PARAM_HELP["bandwidth"],
            )
            tp_str = r1c2.text_input(
                "Actual Data Transfer Speed (Mbps)",
                value=str(defaults[1]),
                help=PARAM_HELP["throughput"],
            )
            util_str = r1c3.text_input(
                "Network Usage (%)",
                value=str(defaults[2]),
                help=PARAM_HELP["utilization"],
            )
            lat_str = r1c4.text_input(
                "Response Time (Latency) (ms)",
                value=str(defaults[3]),
                help=PARAM_HELP["latency"],
            )

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            loss_str = r2c1.text_input(
                "Lost Data Packets (%)",
                value=str(defaults[4]),
                help=PARAM_HELP["packet_loss"],
            )
            jit_str = r2c2.text_input(
                "Delay Variation (Jitter) (ms)",
                value=str(defaults[5]),
                help=PARAM_HELP["jitter"],
            )
            pps_str = r2c3.text_input(
                "Packets Transferred Per Second (packets/sec)",
                value=str(defaults[6]),
                help=PARAM_HELP["packet_rate"],
            )
            auto_util = r2c4.checkbox(
                "Auto-calculate Network Usage (%)",
                value=False,
                help="Computes Network Usage automatically from Transfer Speed divided by Network Capacity.",
            )

            submitted = st.form_submit_button("Predict Next 5 Minutes", type="primary")

        if submitted:
            def _parse_optional(s: str) -> float | None:
                s_clean = s.strip()
                if s_clean == "" or s_clean.lower() in ("nan", "none", "null"):
                    return None
                return float(s_clean)

            try:
                bw_v = _parse_optional(bw_str)
                tp_v = _parse_optional(tp_str)
                util_v = _parse_optional(util_str)
                if auto_util and bw_v and tp_v is not None and bw_v > 0:
                    util_v = round(min(100.0, (tp_v / bw_v) * 100.0), 2)

                input_row = pd.DataFrame(
                    [
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "bandwidth_mbps": bw_v,
                            "throughput_mbps": tp_v,
                            "utilization_pct": util_v,
                            "latency_ms": _parse_optional(lat_str),
                            "packet_loss_pct": _parse_optional(loss_str),
                            "jitter_ms": _parse_optional(jit_str),
                            "packet_rate_pps": _parse_optional(pps_str),
                        }
                    ]
                )
            except ValueError:
                st.error("Please enter valid numbers in the boxes (or leave a box blank to use automatic imputation).")
                input_row = None

            if input_row is not None:
                pred_df, explanations, val_res = predict_congestion(input_row, bundle=bundle)
                for w in val_res.warnings:
                    st.warning(w)
                if not val_res.is_valid:
                    for err in val_res.errors:
                        st.error(err)
                else:
                    pred_row = pred_df.iloc[0].to_dict()
                    expl = explanations[0]
                    append_prediction_records(pred_df, input_source="Manual Entry")
                    _log_activity(
                        "Prediction",
                        f"User-entered prediction -> {expl['predicted_category']} ({expl['elevated_risk_prob_pct']:.1f}% risk)",
                    )
                    st.session_state.mgmt_input_metrics = {
                        k: pred_row[k] for k in CORE_FEATURES
                    }
                    _render_prediction_detail_panel(pred_row, expl, "User-Entered Data")

    # TAB 2: CSV Dataset Upload
    with tab_csv:
        st.caption(
            "Upload a CSV spreadsheet of network readings to predict congestion for every row at once. "
            "Download the sample template first if you want a ready-made file to test."
        )
        dl_col, info_col = st.columns([1.2, 2.2])
        with dl_col:
            if SAMPLE_UPLOAD_PATH.exists():
                sample_bytes = SAMPLE_UPLOAD_PATH.read_bytes()
                st.download_button(
                    label="Download Sample CSV File",
                    data=sample_bytes,
                    file_name="netpredict_sample_upload.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with info_col:
            st.caption(
                "Required columns: `bandwidth_mbps`, `throughput_mbps`, `utilization_pct`, `latency_ms`, "
                "`packet_loss_pct`, `jitter_ms`, `packet_rate_pps` (optional `timestamp`)."
            )

        uploaded_file = st.file_uploader("Choose a CSV file from your computer", type=["csv"])
        if uploaded_file is not None:
            try:
                up_df = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
                up_df = None

            if up_df is not None:
                pred_df, explanations, val_res = predict_congestion(up_df, bundle=bundle)
                for w in val_res.warnings:
                    st.warning(w)
                if not val_res.is_valid:
                    for err in val_res.errors:
                        st.error(err)
                else:
                    append_prediction_records(pred_df, input_source=f"CSV Upload ({uploaded_file.name})")
                    _log_activity(
                        "Prediction",
                        f"CSV batch prediction on {len(pred_df)} rows from {uploaded_file.name}",
                    )
                    counts = pred_df["predicted_category"].value_counts().to_dict()
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Rows Checked", len(pred_df))
                    s2.metric("Normal (Next 5m)", counts.get("Normal", 0))
                    s3.metric("Moderate Risk (Next 5m)", counts.get("Moderate Risk", 0))
                    s4.metric("High Risk (Next 5m)", counts.get("High Risk", 0))

                    # Timeline of elevated risk probability
                    fig = go.Figure()
                    x_axis = pred_df["timestamp"] if "timestamp" in pred_df.columns else pred_df.index
                    fig.add_trace(
                        go.Scatter(
                            x=x_axis,
                            y=pred_df["elevated_risk_prob_pct"],
                            mode="lines+markers",
                            name="Congestion Risk (%)",
                            line=dict(color=NOC_COLORS["accent_cyan"], width=2),
                        )
                    )
                    fig.update_layout(
                        title="Predicted 5-Minute Congestion Risk Across Uploaded Rows (%)",
                        paper_bgcolor=NOC_COLORS["bg_card"],
                        plot_bgcolor=NOC_COLORS["bg_primary"],
                        font=dict(color=NOC_COLORS["text_secondary"]),
                        height=300,
                    )
                    st.plotly_chart(fig, width="stretch")

                    st.dataframe(pred_df, width="stretch", height=280)
                    st.download_button(
                        "Download All Prediction Results (CSV)",
                        data=pred_df.to_csv(index=False).encode("utf-8"),
                        file_name="netpredict_batch_predictions.csv",
                        mime="text/csv",
                    )

                    if explanations:
                        sel_idx = st.number_input(
                            "Pick a Row Number to See Full Details",
                            min_value=0,
                            max_value=len(explanations) - 1,
                            value=0,
                            step=1,
                        )
                        _render_prediction_detail_panel(
                            pred_df.iloc[int(sel_idx)].to_dict(),
                            explanations[int(sel_idx)],
                            f"CSV Row #{int(sel_idx)}",
                        )

    # TAB 3: Live / Simulated Stream
    with tab_live:
        st.caption(
            "Check congestion risk directly from your live Wi-Fi/Ethernet connection or generate sample traffic conditions."
        )
        c_act, c_sim = st.columns(2)
        live_triggered = False
        with c_act:
            if st.button("Check Live Data from Your Device & Predict", width="stretch"):
                snap, next_s = collect_psutil_snapshot(prev_sample=st.session_state.psutil_prev_sample)
                st.session_state.psutil_prev_sample = next_s
                st.session_state.active_snapshot = snap.to_dict()
                st.session_state.monitor_buffer.append(st.session_state.active_snapshot)
                st.session_state.monitor_buffer = st.session_state.monitor_buffer[-60:]
                live_triggered = True
        with c_sim:
            sim_prof = st.selectbox("Sample Network Condition", options=SIMULATION_PROFILES)
            if st.button("Load Sample Data & Predict", width="stretch"):
                snap = generate_simulated_snapshot(profile=sim_prof, step_index=st.session_state.sim_step)
                st.session_state.sim_step += 1
                st.session_state.active_snapshot = snap.to_dict()
                st.session_state.monitor_buffer.append(st.session_state.active_snapshot)
                st.session_state.monitor_buffer = st.session_state.monitor_buffer[-60:]
                live_triggered = True

        active_snap = st.session_state.active_snapshot
        buf_df = pd.DataFrame(st.session_state.monitor_buffer)
        ctx_df = buf_df.iloc[:-1] if len(buf_df) > 1 else None
        pred_row, expl = _predict_single_snapshot(active_snap, bundle, hist_df=ctx_df)
        if pred_row:
            if live_triggered:
                append_prediction_records(pd.DataFrame([pred_row]), input_source=active_snap["source_mode"])
                _log_activity(
                    "Prediction",
                    f"{format_source_label(active_snap['source_mode'])} prediction -> {expl['predicted_category']} ({expl['elevated_risk_prob_pct']:.1f}% risk)",
                )
            _render_prediction_detail_panel(pred_row, expl, active_snap["source_mode"])


def render_management_page(bundle: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="noc-banner-warn">
            <strong>SIMULATION ONLY:</strong> Adjust the controls below to see how congestion-relief actions
            improve network performance on paper. No real router, Wi-Fi adapter, or system setting is changed.
        </div>
        """,
        unsafe_allow_html=True,
    )

    src_col, _ = st.columns([1.5, 2])
    with src_col:
        scenario = st.selectbox(
            "Choose a Starting Network Condition",
            options=[
                "Current Active Network Reading",
                "Heavy Congestion Surge (90% Usage, 120ms Response Time)",
                "Slowed Backup Link (500 Mbps Capacity, 86% Usage)",
                "Busy Office Hours (74% Usage, 52ms Response Time)",
            ],
        )

    if scenario == "Current Active Network Reading":
        base = st.session_state.mgmt_input_metrics
    elif scenario.startswith("Heavy Congestion"):
        base = {
            "bandwidth_mbps": 1000.0,
            "throughput_mbps": 900.0,
            "utilization_pct": 90.0,
            "latency_ms": 120.0,
            "packet_loss_pct": 3.2,
            "jitter_ms": 24.0,
            "packet_rate_pps": 122000,
        }
    elif scenario.startswith("Slowed Backup"):
        base = {
            "bandwidth_mbps": 500.0,
            "throughput_mbps": 430.0,
            "utilization_pct": 86.0,
            "latency_ms": 98.0,
            "packet_loss_pct": 2.4,
            "jitter_ms": 19.0,
            "packet_rate_pps": 64000,
        }
    else:
        base = {
            "bandwidth_mbps": 1000.0,
            "throughput_mbps": 740.0,
            "utilization_pct": 74.0,
            "latency_ms": 52.0,
            "packet_loss_pct": 0.95,
            "jitter_ms": 12.0,
            "packet_rate_pps": 91000,
        }

    st.markdown("### Congestion Relief Controls (Simulated)")
    st.caption("Move the sliders to test bandwidth upgrades, traffic sharing, background limits, and app priority.")
    p1, p2, p3, p4 = st.columns(4)
    bw_boost = p1.slider(
        "Extra Network Capacity (%)",
        0,
        100,
        25,
        step=5,
        help="Simulates adding backup bandwidth or upgrading link capacity.",
    )
    lb_split = p2.slider(
        "Share Traffic Across Paths (%)",
        0,
        60,
        20,
        step=5,
        help="Simulates Load Balancing by moving part of the traffic onto a second connection.",
    )
    throttle = p3.slider(
        "Limit Non-Essential Traffic (%)",
        0,
        75,
        30,
        step=5,
        help="Simulates slowing down large downloads or backups during busy periods.",
    )
    crit_share = p4.slider(
        "Important App Traffic Share (%)",
        15,
        70,
        40,
        step=5,
        help="Estimated share of traffic used by video calls, voice, or critical business apps.",
    )

    qos_enabled = st.checkbox(
        "Prioritize Important Apps & Calls (QoS Traffic Prioritization Simulation)",
        value=True,
        help="Gives real-time calls and critical apps priority over background downloads.",
    )

    policy = ManagementPolicy(
        bandwidth_boost_pct=float(bw_boost),
        load_balancing_split_pct=float(lb_split),
        non_critical_throttle_pct=float(throttle),
        qos_prioritization_enabled=qos_enabled,
        critical_traffic_share_pct=float(crit_share),
    )

    sim_res = simulate_congestion_management(base, policy)
    _log_activity("Management", f"Simulated relief: usage {sim_res.before['utilization_pct']}% -> {sim_res.after['utilization_pct']}%")

    st.markdown("#### Simulated Actions Active")
    st.write(" | ".join(f"`{m}`" for m in sim_res.applied_measures))

    # Before vs After KPI comparison
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Network Usage (Simulated)",
        f"{sim_res.after['utilization_pct']:.2f}%",
        delta=f"{sim_res.after['utilization_pct'] - sim_res.before['utilization_pct']:.2f}%",
        delta_color="inverse",
        help=PARAM_HELP["utilization"],
    )
    m2.metric(
        "Response Time (Simulated)",
        f"{sim_res.after['latency_ms']:.2f} ms",
        delta=f"{sim_res.after['latency_ms'] - sim_res.before['latency_ms']:.2f} ms",
        delta_color="inverse",
        help=PARAM_HELP["latency"],
    )
    m3.metric(
        "Lost Data Packets (Simulated)",
        f"{sim_res.after['packet_loss_pct']:.3f}%",
        delta=f"{sim_res.after['packet_loss_pct'] - sim_res.before['packet_loss_pct']:.3f}%",
        delta_color="inverse",
        help=PARAM_HELP["packet_loss"],
    )
    m4.metric(
        "Priority Apps Response (QoS)",
        f"{sim_res.critical_slice_after['latency_ms']:.2f} ms",
        delta=f"-{sim_res.improvements['critical_latency_reduction_pct']:.1f}% faster",
        delta_color="normal",
        help="Simulated response time for prioritized voice, video, and critical apps.",
    )

    c_chart, c_tbl = st.columns([1.45, 1.0])
    with c_chart:
        st.plotly_chart(
            build_before_after_chart(sim_res.before, sim_res.after, sim_res.critical_slice_after),
            width="stretch",
        )
    with c_tbl:
        comp_df = pd.DataFrame(
            [
                {
                    "Measurement": "Available Network Capacity (Mbps)",
                    "Before": sim_res.before["bandwidth_mbps"],
                    "After (Simulated)": sim_res.after["bandwidth_mbps"],
                    "Priority Apps Only": sim_res.after["bandwidth_mbps"],
                },
                {
                    "Measurement": "Actual Data Transfer Speed (Mbps)",
                    "Before": sim_res.before["throughput_mbps"],
                    "After (Simulated)": sim_res.after["throughput_mbps"],
                    "Priority Apps Only": round(
                        sim_res.after["throughput_mbps"] * (crit_share / 100.0), 2
                    ),
                },
                {
                    "Measurement": "Network Usage (%)",
                    "Before": sim_res.before["utilization_pct"],
                    "After (Simulated)": sim_res.after["utilization_pct"],
                    "Priority Apps Only": sim_res.critical_slice_after["effective_utilization_pct"],
                },
                {
                    "Measurement": "Response Time (Latency) (ms)",
                    "Before": sim_res.before["latency_ms"],
                    "After (Simulated)": sim_res.after["latency_ms"],
                    "Priority Apps Only": sim_res.critical_slice_after["latency_ms"],
                },
                {
                    "Measurement": "Lost Data Packets (%)",
                    "Before": sim_res.before["packet_loss_pct"],
                    "After (Simulated)": sim_res.after["packet_loss_pct"],
                    "Priority Apps Only": sim_res.critical_slice_after["packet_loss_pct"],
                },
                {
                    "Measurement": "Delay Variation (Jitter) (ms)",
                    "Before": sim_res.before["jitter_ms"],
                    "After (Simulated)": sim_res.after["jitter_ms"],
                    "Priority Apps Only": sim_res.critical_slice_after["jitter_ms"],
                },
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

    # Re-evaluate ML model before vs after mitigation
    before_snap = dict(base) | {"packet_rate_pps": base.get("packet_rate_pps", 80000)}
    after_snap = {
        "bandwidth_mbps": sim_res.after["bandwidth_mbps"],
        "throughput_mbps": sim_res.after["throughput_mbps"],
        "utilization_pct": sim_res.after["utilization_pct"],
        "latency_ms": sim_res.after["latency_ms"],
        "packet_loss_pct": sim_res.after["packet_loss_pct"],
        "jitter_ms": sim_res.after["jitter_ms"],
        "packet_rate_pps": int(
            base.get("packet_rate_pps", 80000)
            * (sim_res.after["throughput_mbps"] / max(sim_res.before["throughput_mbps"], 1.0))
        ),
    }
    _, expl_before = _predict_single_snapshot(before_snap, bundle)
    _, expl_after = _predict_single_snapshot(after_snap, bundle)

    if expl_before and expl_after:
        st.markdown(
            f"""
            <div class="noc-card">
                <div class="noc-card-label">5-Minute Congestion Forecast Before vs. After Relief (Simulated)</div>
                <div style="display:flex; gap:24px; flex-wrap:wrap; margin-top:6px;">
                    <div>Before Relief: {risk_badge_html(expl_before['predicted_category'])}
                    &nbsp; Congestion Risk: <strong>{expl_before['elevated_risk_prob_pct']:.1f}%</strong></div>
                    <div>After Simulated Relief: {risk_badge_html(expl_after['predicted_category'])}
                    &nbsp; Congestion Risk: <strong>{expl_after['elevated_risk_prob_pct']:.1f}%</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_analytics_page(metadata: dict[str, Any], hist_df: pd.DataFrame) -> None:
    tab_hist, tab_eval, tab_logs = st.tabs(
        [
            "Past Network Traffic & Events",
            "Prediction Model Accuracy & Details",
            "Saved Logs & CSV Downloads",
        ]
    )

    with tab_hist:
        st.caption("Review historical network traffic patterns and past congestion alerts.")
        if hist_df.empty:
            st.warning("Historical dataset not found. Train model first.")
        else:
            window_opts = {
                "Last 6 Hours (360 readings)": 360,
                "Last 24 Hours (1,440 readings)": 1440,
                "Last 3 Days (4,320 readings)": 4320,
                "Full 10-Day History": len(hist_df),
            }
            win_label = st.selectbox("Time Range to Display", options=list(window_opts.keys()), index=1)
            sub_df = hist_df.tail(window_opts[win_label])

            st.plotly_chart(build_multi_metric_monitor_chart(sub_df), width="stretch")

            st.markdown("#### Past Congestion Events (Moderate & High Risk)")
            events = extract_congestion_events(sub_df, max_events=100)
            st.dataframe(events, width="stretch", height=260, hide_index=True)

    with tab_eval:
        metrics = metadata["metrics"]
        st.caption("Actual test-set evaluation results measured on unseen future time-series data.")
        st.markdown(
            f"**Testing Method:** {metadata['split_strategy']}  \n"
            f"**Training Period:** `{metadata['train_time_range']}` ({metadata['train_samples']:,} samples)  \n"
            f"**Testing Period:** `{metadata['test_time_range']}` ({metadata['test_samples']:,} samples)"
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Overall Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        k2.metric("Precision (Weighted)", f"{metrics['precision_weighted'] * 100:.2f}%")
        k3.metric("Recall (Weighted)", f"{metrics['recall_weighted'] * 100:.2f}%")
        k4.metric("F1-Score (Weighted)", f"{metrics['f1_weighted'] * 100:.2f}%")
        k5.metric("Macro F1 / Log Loss", f"{metrics['f1_macro'] * 100:.1f}% / {metrics['log_loss']:.3f}")

        cm_col, cls_col = st.columns([1.05, 1.2])
        with cm_col:
            st.plotly_chart(build_confusion_matrix_plotly(metadata["confusion_matrix"]), width="stretch")
        with cls_col:
            st.markdown("#### Accuracy Breakdown by Risk Level")
            report = metadata["classification_report"]
            rows = []
            for label in CLASS_LABELS:
                if label in report:
                    rows.append(
                        {
                            "Risk Level": label,
                            "Precision": round(report[label]["precision"], 4),
                            "Recall": round(report[label]["recall"], 4),
                            "F1-Score": round(report[label]["f1-score"], 4),
                            "Test Samples": int(report[label]["support"]),
                            "Calibration Error (Brier)": metrics["brier_score_per_class"].get(label, None),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            st.markdown("#### Most Influential Network Measurements")
            imp_df = pd.DataFrame(
                [
                    {
                        "Measurement": FEATURE_DISPLAY_NAMES.get(k, k),
                        "Column": k,
                        "Importance Weight": v,
                    }
                    for k, v in metadata["feature_importances"].items()
                ]
            )
            st.dataframe(imp_df, width="stretch", height=220, hide_index=True)

        st.markdown("#### Diagnostic Charts (Matplotlib)")
        mpl_fig = build_matplotlib_diagnostics_figure(
            metadata["confusion_matrix"], metadata["feature_importances"]
        )
        st.pyplot(mpl_fig, width="stretch")
        plt.close(mpl_fig)

        if st.button("Retrain Prediction Model & Refresh Scores"):
            with st.spinner("Retraining Random Forest model on chronological splits..."):
                train_and_evaluate_model()
                st.cache_resource.clear()
                st.success("Model retrained and scores updated.")
                st.rerun()

    with tab_logs:
        pred_hist = load_prediction_history()
        tel_hist = load_telemetry_history()

        st.markdown("#### Saved Congestion Predictions")
        if pred_hist.empty:
            st.info("No predictions saved yet. Run a check in the Congestion Prediction section.")
        else:
            pred_view = pred_hist.tail(100).copy()
            if "input_source" in pred_view.columns:
                pred_view["input_source"] = pred_view["input_source"].astype(str).map(
                    lambda s: s if s.startswith("CSV Upload") else format_source_label(s)
                )
            st.dataframe(pred_view, width="stretch", height=260, hide_index=True)

        st.markdown("#### Saved Network Monitoring Readings")
        if tel_hist.empty:
            st.info("No monitoring readings saved yet. Check your network in Network Monitoring.")
        else:
            tel_view = tel_hist.tail(100).copy()
            if "source_mode" in tel_view.columns:
                tel_view["source_mode"] = tel_view["source_mode"].astype(str).map(format_source_label)
            st.dataframe(tel_view, width="stretch", height=220, hide_index=True)

        st.markdown("#### Download CSV Reports")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            if not hist_df.empty:
                st.download_button(
                    "Download Historical Data (CSV)",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="netpredict_historical_dataset.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with d2:
            if not pred_hist.empty:
                st.download_button(
                    "Download Saved Predictions (CSV)",
                    data=pred_hist.to_csv(index=False).encode("utf-8"),
                    file_name="netpredict_prediction_history.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with d3:
            if not tel_hist.empty:
                st.download_button(
                    "Download Monitoring Readings (CSV)",
                    data=tel_hist.to_csv(index=False).encode("utf-8"),
                    file_name="netpredict_telemetry_history.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with d4:
            eval_summary_df = pd.DataFrame(
                [
                    {"metric": k, "value": v}
                    for k, v in metadata["metrics"].items()
                    if not isinstance(v, dict)
                ]
            )
            st.download_button(
                "Download Model Scores (CSV)",
                data=eval_summary_df.to_csv(index=False).encode("utf-8"),
                file_name="netpredict_model_evaluation.csv",
                mime="text/csv",
                width="stretch",
            )


def main() -> None:
    bundle, metadata = get_cached_model()
    hist_df = get_cached_dataset()
    _init_session_state()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 8px 4px 14px 4px; border-bottom: 1px solid {NOC_COLORS['border']};">
                <div style="font-size:1.35rem; font-weight:700; color:{NOC_COLORS['accent_teal']}; letter-spacing:-0.02em;">
                    {__app_name__}
                </div>
                <div style="font-size:0.78rem; color:{NOC_COLORS['text_secondary']}; margin-top:2px;">
                    {__subtitle__}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Navigation")
        nav = st.radio(
            "Dashboard Module",
            options=[
                "Overview Dashboard",
                "Network Monitoring",
                "Congestion Prediction",
                "Congestion Management",
                "Analytics and Reports",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### Prediction Engine")
        st.caption("Model: Random Forest (Calibrated)")
        st.caption(f"Forecast Window: +{metadata['prediction_horizon_minutes']} minutes")
        st.caption(f"Tested Accuracy: {metadata['metrics']['accuracy'] * 100:.2f}%")
        st.caption(f"Weighted F1: {metadata['metrics']['f1_weighted'] * 100:.2f}%")
        st.caption(f"Active Inputs: {len(metadata['selected_features'])} / {len(metadata['candidate_features'])}")

        st.markdown("---")
        snap = st.session_state.active_snapshot
        st.markdown("### Current Data Source")
        st.markdown(source_badge_html(snap["source_mode"]), unsafe_allow_html=True)
        st.caption(f"Connected Network: {snap['interface_name']}")
        st.caption(f"Network Usage: {snap['utilization_pct']:.1f}% | Response Time: {snap['latency_ms']:.1f} ms")

    # Main NOC Header
    st.markdown(
        f"""
        <div class="noc-header">
            <div class="noc-title">{__app_name__} &mdash; {nav}</div>
            <div class="noc-subtitle">{__subtitle__}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if nav == "Overview Dashboard":
        render_overview_page(bundle, metadata, hist_df)
    elif nav == "Network Monitoring":
        render_monitoring_page(bundle)
    elif nav == "Congestion Prediction":
        render_prediction_page(bundle, metadata)
    elif nav == "Congestion Management":
        render_management_page(bundle)
    else:
        render_analytics_page(metadata, hist_df)


if __name__ == "__main__":
    main()
