import math
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from core.data_files import read_cleanings, read_decisions
from ui.common import COLOR_VALUES, chart_colors


_CLEANING_COLUMNS = (
    "time", "p_dusty", "outcome", "before_V", "before_mA", "before_mW",
    "after_V", "after_mA", "after_mW", "power_change_pct",
)


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _outcome_label(value: str) -> str:
    outcome = value.strip()
    if outcome.casefold() == "dry":
        return "dry run"
    return outcome or "no data yet"


def _time_key(value: str) -> float:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError):
        return float("-inf")


def _render_cleanings() -> None:
    rows = read_cleanings()
    rows = sorted(rows, key=lambda row: _time_key(row.get("time", "")), reverse=True)
    outcomes = sorted({_outcome_label(row.get("outcome", "")) for row in rows})
    selected = st.selectbox("Filter by outcome", ["All", *outcomes])
    visible = [
        row for row in rows
        if selected == "All" or _outcome_label(row.get("outcome", "")) == selected
    ]

    done_count = sum(row.get("outcome", "").strip().casefold() == "done" for row in rows)
    reject_count = sum(
        row.get("outcome", "").strip().upper().startswith("REJECT") for row in rows
    )
    total, done, rejects = st.columns(3)
    total.metric("Total cleans", len(rows))
    done.metric("DONE", done_count)
    rejects.metric("Rejects", reject_count)

    if not visible:
        st.info("no data yet")
    else:
        table = []
        for row in visible:
            display = {
                column: row.get(column, "").strip() or "no data yet"
                for column in _CLEANING_COLUMNS
            }
            display["outcome"] = _outcome_label(row.get("outcome", ""))
            for column in ("before_mW", "after_mW"):
                power = _number(row.get(column))
                display[column] = (
                    f"{power:g}" if power is not None and power > 0 else "power not measured"
                )
            before = _number(row.get("before_mW"))
            after = _number(row.get("after_mW"))
            if before is None or before <= 0 or after is None or after <= 0:
                display["power_change_pct"] = "power not measured"
            table.append(display)
        st.dataframe(table, width="stretch", hide_index=True)

    measured = []
    for row in rows:
        before = _number(row.get("before_mW"))
        after = _number(row.get("after_mW"))
        if before is not None and before > 0 and after is not None and after > 0:
            measured.append((row.get("time", ""), before, after))
    if measured:
        chart = chart_colors(st.session_state.get("dark_mode", False))
        figure = go.Figure()
        figure.add_bar(
            x=[item[0] for item in measured],
            y=[item[1] for item in measured],
            name="Before",
            marker_color=COLOR_VALUES["brand-blue"],
        )
        figure.add_bar(
            x=[item[0] for item in measured],
            y=[item[2] for item in measured],
            name="After",
            marker_color=COLOR_VALUES["brand-orange"],
        )
        figure.update_layout(
            title="Measured power before and after",
            title_font=dict(color=chart["title"]),
            barmode="group",
            xaxis_title="Time",
            yaxis_title="Power (mW)",
            legend=dict(font=dict(color=chart["text"])),
            plot_bgcolor=chart["surface"],
            paper_bgcolor=chart["surface"],
            font=dict(color=chart["text"]),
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
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    else:
        st.info("power not measured")


def _render_decisions() -> None:
    rows = []
    for row in read_decisions():
        score = _number(row.get("p_dusty_mean", row.get("p_dusty")))
        if score is not None and 0 <= score <= 1:
            rows.append((row.get("time", ""), score))
    rows.sort(key=lambda row: _time_key(row[0]))
    if not rows:
        st.info("no data yet")
        return
    figure = go.Figure(go.Scatter(
        x=[row[0] for row in rows],
        y=[row[1] for row in rows],
        mode="lines+markers",
        name="p_dusty",
        line=dict(color=COLOR_VALUES["brand-blue"]),
    ))
    chart = chart_colors(st.session_state.get("dark_mode", False))
    figure.update_layout(
        title="p_dusty over time",
        title_font=dict(color=chart["title"]),
        xaxis_title="Time",
        yaxis=dict(title="p_dusty", range=[0, 1]),
        legend=dict(font=dict(color=chart["text"])),
        plot_bgcolor=chart["surface"],
        paper_bgcolor=chart["surface"],
        font=dict(color=chart["text"]),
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
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def render() -> None:
    st.title("History")
    st.subheader("Cleanings")
    _render_cleanings()
    st.subheader("Decisions")
    _render_decisions()
