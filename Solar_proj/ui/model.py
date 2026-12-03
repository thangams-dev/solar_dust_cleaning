import math

import plotly.graph_objects as go
import streamlit as st

from core.data_files import (
    list_eval_files,
    model_metrics,
    read_eval,
    read_model_name,
    read_threshold,
)
from ui.common import COLOR_VALUES, chart_colors


def _scores(rows):
    scores = {"clean": [], "dusty": []}
    for row in rows:
        label = str(row.get("true", "")).strip().casefold()
        try:
            score = float(row.get("score"))
        except (TypeError, ValueError, OverflowError):
            continue
        if label in scores and math.isfinite(score) and 0 <= score <= 1:
            scores[label].append(score)
    return scores


def _histogram(scores):
    if not scores["clean"] and not scores["dusty"]:
        st.info("no data yet")
        return
    chart = chart_colors(st.session_state.get("dark_mode", False))
    figure = go.Figure()
    for label, color in (
        ("clean", COLOR_VALUES["brand-blue"]),
        ("dusty", COLOR_VALUES["brand-orange"]),
    ):
        if scores[label]:
            figure.add_trace(go.Histogram(
                x=scores[label],
                name=label,
                xbins=dict(start=0, end=1, size=0.1),
                marker_color=color,
                opacity=0.72,
            ))
    figure.update_layout(
        title="Evaluation score distribution",
        title_font=dict(color=chart["title"]),
        barmode="overlay",
        xaxis=dict(title="p_dusty", range=[0, 1]),
        yaxis_title="Photos",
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
    threshold = read_threshold()
    st.title("Model")
    st.caption(f"Configured capture model: {read_model_name()}, threshold {threshold:.2f}")
    st.caption("Held-out photos from the same camera setup. A new-day test is still pending.")

    eval_files = list_eval_files()
    if not eval_files:
        st.info("no data yet")
        return
    filenames = [path.name for path in eval_files]
    if len(filenames) > 1:
        selected = st.selectbox("Evaluation file", filenames)
    else:
        selected = filenames[0]
        st.caption(f"Evaluation file · {selected}")

    rows = read_eval(selected)
    metrics = model_metrics(rows, threshold)
    accuracy = (
        f"{metrics['accuracy']:.1%}" if metrics["accuracy"] is not None else "no data yet"
    )
    st.metric("Accuracy", accuracy, help=f"Threshold {threshold:.2f}")

    matrix = metrics["confusion_matrix"]
    st.subheader("Confusion matrix · deployed threshold")
    st.dataframe(
        [
            {
                "True class": label,
                "Predicted clean": matrix[label]["clean"],
                "Predicted dusty": matrix[label]["dusty"],
            }
            for label in ("clean", "dusty")
        ],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Threshold sweep")
    if metrics["count"]:
        st.dataframe(metrics["threshold_sweep"], width="stretch", hide_index=True)
    else:
        st.info("no data yet")

    st.subheader("Scores by class")
    _histogram(_scores(rows))
