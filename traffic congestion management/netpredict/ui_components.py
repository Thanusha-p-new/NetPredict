"""NOC-style dark UI components, CSS theme, and Plotly/Matplotlib visualizations."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from netpredict.config import CLASS_LABELS, FEATURE_DISPLAY_NAMES, NOC_COLORS, RISK_COLORS


def inject_noc_css() -> None:
    """Apply clean dark navy/charcoal NOC theme styling with teal/cyan/blue accents."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {NOC_COLORS["bg_primary"]};
            color: {NOC_COLORS["text_primary"]};
        }}

        .stApp {{
            background-color: {NOC_COLORS["bg_primary"]};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {NOC_COLORS["bg_secondary"]};
            border-right: 1px solid {NOC_COLORS["border"]};
        }}

        .noc-header {{
            background: {NOC_COLORS["bg_card"]};
            border: 1px solid {NOC_COLORS["border"]};
            border-left: 4px solid {NOC_COLORS["accent_teal"]};
            border-radius: 8px;
            padding: 16px 22px;
            margin-bottom: 18px;
        }}
        .noc-title {{
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {NOC_COLORS["text_primary"]};
            margin: 0;
        }}
        .noc-subtitle {{
            font-size: 0.88rem;
            color: {NOC_COLORS["text_secondary"]};
            margin-top: 4px;
        }}

        .noc-card {{
            background-color: {NOC_COLORS["bg_card"]};
            border: 1px solid {NOC_COLORS["border"]};
            border-radius: 8px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }}
        .noc-card-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {NOC_COLORS["text_secondary"]};
            margin-bottom: 6px;
        }}
        .noc-card-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.45rem;
            font-weight: 600;
            color: {NOC_COLORS["text_primary"]};
            line-height: 1.2;
        }}
        .noc-card-sub {{
            font-size: 0.76rem;
            color: {NOC_COLORS["text_secondary"]};
            margin-top: 6px;
        }}

        .noc-badge {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}
        .badge-actual {{
            background-color: rgba(0, 212, 170, 0.14);
            color: {NOC_COLORS["accent_teal"]};
            border: 1px solid rgba(0, 212, 170, 0.4);
        }}
        .badge-simulated {{
            background-color: rgba(0, 180, 216, 0.14);
            color: {NOC_COLORS["accent_cyan"]};
            border: 1px solid rgba(0, 180, 216, 0.4);
        }}
        .badge-manual {{
            background-color: rgba(59, 130, 246, 0.14);
            color: {NOC_COLORS["accent_blue"]};
            border: 1px solid rgba(59, 130, 246, 0.4);
        }}
        .badge-normal {{
            background-color: rgba(16, 185, 129, 0.16);
            color: {NOC_COLORS["status_normal"]};
            border: 1px solid rgba(16, 185, 129, 0.45);
        }}
        .badge-moderate {{
            background-color: rgba(245, 158, 11, 0.16);
            color: {NOC_COLORS["status_moderate"]};
            border: 1px solid rgba(245, 158, 11, 0.45);
        }}
        .badge-high {{
            background-color: rgba(239, 68, 68, 0.16);
            color: {NOC_COLORS["status_high"]};
            border: 1px solid rgba(239, 68, 68, 0.45);
        }}

        .noc-banner-info {{
            background-color: rgba(0, 180, 216, 0.10);
            border: 1px solid rgba(0, 180, 216, 0.35);
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.85rem;
            color: {NOC_COLORS["text_primary"]};
            margin-bottom: 14px;
        }}
        .noc-banner-warn {{
            background-color: rgba(245, 158, 11, 0.10);
            border: 1px solid rgba(245, 158, 11, 0.38);
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.85rem;
            color: #FDE68A;
            margin-bottom: 14px;
        }}

        .noc-mode-card {{
            background-color: #151E30;
            border: 1px solid #24324D;
            border-radius: 10px;
            padding: 16px 16px 14px 16px;
            min-height: 185px;
            margin-bottom: 8px;
        }}
        .noc-mode-card-selected {{
            background-color: #17243A;
            border: 1.5px solid #00D4AA;
            box-shadow: 0 0 0 1px rgba(0, 212, 170, 0.25);
        }}
        .noc-mode-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }}
        .noc-mode-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: #E5EDF8;
            margin-bottom: 6px;
        }}
        .noc-mode-desc {{
            font-size: 0.84rem;
            color: #CBD5E1;
            line-height: 1.4;
            margin-bottom: 10px;
        }}
        .noc-mode-tech {{
            font-size: 0.74rem;
            color: #94A3B8;
            margin-top: 6px;
        }}

        div[data-testid="stMetric"] {{
            background-color: {NOC_COLORS["bg_card"]};
            border: 1px solid {NOC_COLORS["border"]};
            border-radius: 8px;
            padding: 12px 14px;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {NOC_COLORS["border"]};
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {NOC_COLORS["bg_secondary"]};
            border: 1px solid {NOC_COLORS["border"]};
            border-radius: 6px 6px 0 0;
            padding: 8px 16px;
            color: {NOC_COLORS["text_secondary"]};
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {NOC_COLORS["bg_card"]} !important;
            color: {NOC_COLORS["accent_teal"]} !important;
            border-bottom: 2px solid {NOC_COLORS["accent_teal"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_noc_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent_color: str | None = None,
) -> None:
    """Render a clean NOC telemetry metric card."""
    border_style = f"border-top: 2px solid {accent_color};" if accent_color else ""
    st.markdown(
        f"""
        <div class="noc-card" style="{border_style}">
            <div class="noc-card-label">{label}</div>
            <div class="noc-card-value">{value}</div>
            <div class="noc-card-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(category: str) -> str:
    """Return styled HTML badge for Normal / Moderate Risk / High Risk."""
    if category == "Normal":
        cls = "badge-normal"
    elif category == "Moderate Risk":
        cls = "badge-moderate"
    else:
        cls = "badge-high"
    return f'<span class="noc-badge {cls}">{category}</span>'


def format_source_label(source_mode: str) -> str:
    """Map internal telemetry source names to clear, beginner-friendly UI labels."""
    low = source_mode.lower()
    if "actual" in low or "psutil" in low or "live data" in low:
        return "Live Data from Your Device"
    if "simulated" in low or "sample" in low:
        return "Sample Data"
    if "manual" in low or "user-entered" in low:
        return "User-Entered Data"
    return source_mode


def source_badge_html(source_mode: str) -> str:
    """Return styled HTML badge distinguishing live device data vs sample data vs user-entered data."""
    friendly = format_source_label(source_mode)
    low = source_mode.lower()
    if "actual" in low or "psutil" in low or "live data" in low:
        return f'<span class="noc-badge badge-actual">{friendly}</span>'
    if "simulated" in low or "sample" in low:
        return f'<span class="noc-badge badge-simulated">{friendly}</span>'
    return f'<span class="noc-badge badge-manual">{friendly}</span>'


_MODE_ICONS_SVG = {
    "wifi": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#00D4AA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.55a11 11 0 0 1 14.08 0"/><path d="M1.42 9a16 16 0 0 1 21.16 0"/><path d="M8.53 16.11a6 6 0 0 1 6.95 0"/><line x1="12" y1="20" x2="12.01" y2="20"/></svg>""",
    "flask": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#00B4D8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3h6"/><path d="M10 3v6l-5.5 9.5A2 2 0 0 0 6.23 21h11.54a2 2 0 0 0 1.73-2.5L14 9V3"/><path d="M7.5 15h9"/></svg>""",
    "sliders": """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#3B82F6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>""",
}


def render_monitoring_mode_card(
    title: str,
    description: str,
    source_label: str,
    tech_caption: str,
    icon_key: str,
    is_selected: bool,
) -> None:
    """Render a distinct, beginner-friendly selection card for a Network Monitoring mode."""
    selected_cls = "noc-mode-card-selected" if is_selected else ""
    status_pill = (
        '<span class="noc-badge badge-normal">Selected</span>'
        if is_selected
        else '<span class="noc-badge" style="border:1px solid #24324D; color:#94A3B8;">Available</span>'
    )
    icon_svg = _MODE_ICONS_SVG.get(icon_key, "")
    badge = source_badge_html(source_label)
    st.markdown(
        f"""
        <div class="noc-mode-card {selected_cls}">
            <div class="noc-mode-top">
                <div>{icon_svg}</div>
                <div>{status_pill}</div>
            </div>
            <div class="noc-mode-title">{title}</div>
            <div class="noc-mode-desc">{description}</div>
            <div>{badge}</div>
            <div class="noc-mode-tech">{tech_caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plotly_dark_layout(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=NOC_COLORS["text_primary"])),
        paper_bgcolor=NOC_COLORS["bg_card"],
        plot_bgcolor=NOC_COLORS["bg_primary"],
        font=dict(color=NOC_COLORS["text_secondary"], family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=45, r=24, t=44, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        xaxis=dict(gridcolor="#1B263B", zerolinecolor="#24324D"),
        yaxis=dict(gridcolor="#1B263B", zerolinecolor="#24324D"),
    )
    return fig


def build_utilization_trend_chart(df: pd.DataFrame, title: str = "Network Usage Trend (%)") -> go.Figure:
    """Build interactive network usage trend chart with Moderate/High threshold bands."""
    fig = go.Figure()
    if df is None or df.empty:
        return _plotly_dark_layout(fig, title=title)

    x_vals = df["timestamp"] if "timestamp" in df.columns else list(range(len(df)))
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=df["utilization_pct"],
            mode="lines",
            name="Network Usage (%)",
            line=dict(color=NOC_COLORS["accent_teal"], width=2),
            fill="tozeroy",
            fillcolor="rgba(0, 212, 170, 0.10)",
        )
    )
    fig.add_hline(
        y=66.0,
        line_dash="dot",
        line_color=NOC_COLORS["status_moderate"],
        annotation_text="Moderate Warning (66%)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=83.0,
        line_dash="dash",
        line_color=NOC_COLORS["status_high"],
        annotation_text="High Congestion (83%)",
        annotation_position="top left",
    )
    fig.update_yaxes(range=[0, 105], title_text="Network Usage (%)")
    return _plotly_dark_layout(fig, height=340, title=title)


def build_multi_metric_monitor_chart(df: pd.DataFrame) -> go.Figure:
    """Build dual-panel trend chart for Network Usage/Transfer Speed and Response Time/Lost Packets."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Network Usage (%) & Actual Data Transfer Speed (Mbps)",
            "Response Time (Latency) (ms) & Lost Data Packets (%)",
        ),
    )
    if df is not None and not df.empty:
        x_vals = df["timestamp"] if "timestamp" in df.columns else list(range(len(df)))
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["utilization_pct"],
                name="Network Usage (%)",
                line=dict(color=NOC_COLORS["accent_teal"], width=2),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["throughput_mbps"],
                name="Actual Data Transfer Speed (Mbps)",
                line=dict(color=NOC_COLORS["accent_blue"], width=2, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["latency_ms"],
                name="Response Time (Latency) (ms)",
                line=dict(color=NOC_COLORS["accent_cyan"], width=2),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["packet_loss_pct"] * 10.0,
                name="Lost Data Packets (x10 %)",
                line=dict(color=NOC_COLORS["status_high"], width=1.8),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        paper_bgcolor=NOC_COLORS["bg_card"],
        plot_bgcolor=NOC_COLORS["bg_primary"],
        font=dict(color=NOC_COLORS["text_secondary"], family="Inter, sans-serif", size=12),
        height=430,
        margin=dict(l=45, r=20, t=48, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
    )
    fig.update_xaxes(gridcolor="#1B263B")
    fig.update_yaxes(gridcolor="#1B263B")
    return fig


def build_probability_gauge(elevated_risk_pct: float, predicted_category: str) -> go.Figure:
    """Build NOC risk probability gauge chart."""
    bar_color = RISK_COLORS.get(predicted_category, NOC_COLORS["accent_cyan"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=elevated_risk_pct,
            number={"suffix": "%", "font": {"color": NOC_COLORS["text_primary"], "size": 30}},
            title={"text": "Risk of Congestion in Next 5 Minutes", "font": {"size": 13, "color": NOC_COLORS["text_secondary"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": NOC_COLORS["text_secondary"]},
                "bar": {"color": bar_color},
                "bgcolor": NOC_COLORS["bg_primary"],
                "borderwidth": 1,
                "bordercolor": NOC_COLORS["border"],
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=NOC_COLORS["bg_card"],
        font=dict(color=NOC_COLORS["text_primary"]),
        height=240,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


def build_feature_drivers_chart(drivers: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart showing top contributing features for a prediction."""
    fig = go.Figure()
    if not drivers:
        return _plotly_dark_layout(fig, height=240, title="Main Factors Affecting This Prediction")

    names = [d["display_name"] for d in reversed(drivers)]
    scores = [d["impact_score"] for d in reversed(drivers)]
    fig.add_trace(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker_color=NOC_COLORS["accent_cyan"],
            text=[f"{s:.3f}" for s in scores],
            textposition="auto",
        )
    )
    fig.update_xaxes(title_text="Relative Impact Score")
    return _plotly_dark_layout(fig, height=250, title="Main Factors Affecting This Prediction")


def build_before_after_chart(before: dict[str, float], after: dict[str, float], critical: dict[str, float]) -> go.Figure:
    """Grouped bar comparison of Network Usage, Response Time, and Lost Data Packets before vs after simulated management."""
    metrics = ["Network Usage (%)", "Response Time (ms)", "Lost Data Packets (x10 %)"]
    before_vals = [before["utilization_pct"], before["latency_ms"], before["packet_loss_pct"] * 10.0]
    after_vals = [after["utilization_pct"], after["latency_ms"], after["packet_loss_pct"] * 10.0]
    crit_vals = [critical["effective_utilization_pct"], critical["latency_ms"], critical["packet_loss_pct"] * 10.0]

    fig = go.Figure(
        data=[
            go.Bar(name="Before Management", x=metrics, y=before_vals, marker_color=NOC_COLORS["status_high"]),
            go.Bar(name="After (Full Connection - Simulated)", x=metrics, y=after_vals, marker_color=NOC_COLORS["accent_blue"]),
            go.Bar(name="After (Priority Apps Only - Simulated)", x=metrics, y=crit_vals, marker_color=NOC_COLORS["accent_teal"]),
        ]
    )
    fig.update_layout(barmode="group")
    return _plotly_dark_layout(fig, height=340, title="Before vs. After Congestion Control (Simulated)")


def build_confusion_matrix_plotly(cm: list[list[int]]) -> go.Figure:
    """Interactive Plotly confusion matrix heatmap."""
    z = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=CLASS_LABELS,
            y=CLASS_LABELS,
            colorscale=[[0, "#0F172A"], [0.5, "#0284C7"], [1, "#00D4AA"]],
            text=z,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#FFFFFF"},
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Predicted Category")
    fig.update_yaxes(title_text="Actual Future Category (+5 min)", autorange="reversed")
    return _plotly_dark_layout(fig, height=360, title="Test-Set Confusion Matrix (Chronological Holdout)")


def build_matplotlib_diagnostics_figure(
    cm: list[list[int]],
    feature_importances: dict[str, float],
) -> plt.Figure:
    """Create a dark-themed Matplotlib figure with Confusion Matrix & Feature Importances."""
    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor=NOC_COLORS["bg_card"])

        # Left: Confusion Matrix
        ax0 = axes[0]
        ax0.set_facecolor(NOC_COLORS["bg_primary"])
        cm_arr = np.array(cm)
        im = ax0.imshow(cm_arr, cmap="Blues")
        ax0.set_xticks(range(len(CLASS_LABELS)))
        ax0.set_yticks(range(len(CLASS_LABELS)))
        ax0.set_xticklabels(CLASS_LABELS, rotation=15, fontsize=9)
        ax0.set_yticklabels(CLASS_LABELS, fontsize=9)
        ax0.set_xlabel("Predicted (+5 min)", fontsize=9, color=NOC_COLORS["text_secondary"])
        ax0.set_ylabel("Actual (+5 min)", fontsize=9, color=NOC_COLORS["text_secondary"])
        ax0.set_title("Confusion Matrix (Matplotlib)", fontsize=11, color=NOC_COLORS["text_primary"], pad=10)
        thresh = cm_arr.max() / 2.0 if cm_arr.size else 0
        for i in range(cm_arr.shape[0]):
            for j in range(cm_arr.shape[1]):
                ax0.text(
                    j,
                    i,
                    str(cm_arr[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm_arr[i, j] > thresh else "#CBD5E1",
                    fontsize=10,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

        # Right: Feature Importances
        ax1 = axes[1]
        ax1.set_facecolor(NOC_COLORS["bg_primary"])
        items = list(feature_importances.items())[:8]
        labels = [FEATURE_DISPLAY_NAMES.get(k, k) for k, _ in reversed(items)]
        vals = [v for _, v in reversed(items)]
        ax1.barh(labels, vals, color=NOC_COLORS["accent_teal"])
        ax1.set_xlabel("Random Forest Importance", fontsize=9, color=NOC_COLORS["text_secondary"])
        ax1.set_title("Selected Feature Importances", fontsize=11, color=NOC_COLORS["text_primary"], pad=10)
        ax1.tick_params(axis="both", labelsize=8)
        ax1.grid(axis="x", color="#1E293B", linestyle="--", alpha=0.6)

        fig.tight_layout(pad=1.6)
        return fig
