import time
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError

from core.data_files import (
    format_age,
    latest_image_path,
    log_banners,
    read_status,
    tail_log,
)
from core.data_files import read_threshold
from core.loop_manager import status as loop_manager_status
from ui.common import COLOR_VALUES, chart_colors


def _live_badge(loop_state: str, timestamp_stale: bool) -> tuple[str, bool]:
    if loop_state == "stale":
        return "Stale", True
    if loop_state != "running":
        return "Loop stopped", True
    if timestamp_stale:
        return "Stale", True
    return "Running", False


def _show_banners() -> None:
    for banner in log_banners(tail_log(lines=200)):
        if banner["level"] == "error":
            st.error(banner["message"])
        else:
            st.warning(banner["message"])


def _display(value, suffix: str = "") -> str:
    if value is None or value == "":
        return "no data yet"
    if isinstance(value, float):
        return f"{value:g}{suffix}"
    return f"{value}{suffix}"


def _dusty_figure(score: float, threshold: float):
    chart = chart_colors(st.session_state.get("dark_mode", False))
    figure = go.Figure(go.Bar(
        x=[score],
        y=["p_dusty"],
        orientation="h",
        marker_color=COLOR_VALUES["brand-blue"],
        hovertemplate="p_dusty: %{x:.3f}<extra></extra>",
    ))
    figure.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=chart["warning"],
        annotation_text=f"threshold {threshold:.2f}",
        annotation_position="top",
        annotation_font_color=chart["text"],
    )
    figure.update_layout(
        height=145,
        margin=dict(l=12, r=20, t=35, b=12),
        xaxis=dict(range=[0, 1], title=None, tickformat=".0%"),
        yaxis=dict(title=None),
        showlegend=False,
        plot_bgcolor=chart["surface"],
        paper_bgcolor=chart["surface"],
        font=dict(color=chart["text"]),
        title_font=dict(color=chart["title"]),
    )
    figure.update_xaxes(
        title_font_color=chart["text"],
        tickfont_color=chart["text"],
        gridcolor=chart["grid"],
    )
    figure.update_yaxes(
        title_font_color=chart["text"],
        tickfont_color=chart["text"],
        gridcolor=chart["grid"],
    )
    return figure


@st.fragment(run_every=5)
def render() -> None:
    _show_banners()
    status = read_status()
    loop = loop_manager_status()
    badge, stale_values = _live_badge(
        str(loop.get("state", "stopped")),
        bool(status["timestamp_stale"]),
    )
    image_path = latest_image_path()

    st.title("Live")
    badge_class = (
        "loop-running" if badge == "Running"
        else "loop-stale" if badge == "Stale"
        else "loop-stopped"
    )
    st.markdown(
        f'<span class="loop-status {badge_class}">{badge}</span>',
        unsafe_allow_html=True,
    )
    if image_path is None:
        st.info("no data yet")
    else:
        try:
            with Image.open(image_path) as source:
                source.load()
                image = source.copy()
            image_age = max(0, int(time.time() - Path(image_path).stat().st_mtime))
            st.image(
                image,
                caption=f"Latest panel crop · {format_age(image_age)}",
                width="stretch",
            )
        except (OSError, ValueError, UnidentifiedImageError):
            st.info("no data yet")

    age = status["time_age_seconds"]
    st.caption(f"last update {format_age(age)}")

    st.subheader("Latest decision")
    if status["p_dusty"] is None:
        with st.container(key="live-empty-decision", border=True):
            st.markdown("**no data yet**")
    else:
        st.plotly_chart(
            _dusty_figure(status["p_dusty"], read_threshold()),
            width="stretch",
            config={"displayModeBar": False},
        )

    container_key = "live-stale-cards" if stale_values else "live-current-cards"
    with st.container(key=container_key):
        decision, voltage = st.columns(2)
        decision.metric("Decision", _display(status["decision"]))
        voltage.metric("Voltage", _display(status["voltage_v"], " V"))
        current, power = st.columns(2)
        current.metric("Current", _display(status["current_ma"], " mA"))
        if status["power_mw"] is None or status["power_mw"] <= 0:
            power.metric("Power", "power not measured")
        else:
            power.metric("Power", _display(status["power_mw"], " mW"))

        reading_age = status["reading_age_seconds"]
        st.caption(f"last reading {format_age(reading_age)}")

    clean_time, clean_outcome = st.columns(2)
    clean_time.metric("Last clean time", _display(status["last_clean_time"]))
    clean_outcome.metric("Last clean outcome", _display(status["last_clean_outcome"]))
