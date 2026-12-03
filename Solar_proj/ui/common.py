from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance


COLOR_VALUES = {
    "app-bg-light": "#F4F7FB",
    "app-bg-dark": "#0B1220",
    "surface-light": "#FFFFFF",
    "surface-dark": "#111B2E",
    "text-light": "#111827",
    "text-dark": "#E5EAF2",
    "secondary-light": "#475569",
    "secondary-dark": "#B8C3D4",
    "border-light": "#E2E8F0",
    "border-dark": "#263449",
    "sidebar-border": "#263244",
    "sidebar-text": "#E5E7EB",
    "sidebar-muted": "#9CA3AF",
    "sidebar-hover": "#1F2937",
    "brand-blue": "#2563EB",
    "brand-blue-dark": "#1D4ED8",
    "brand-blue-hover": "#1E3A8A",
    "focus-border": "#93C5FD",
    "brand-orange": "#F59E0B",
    "brand-name": "#F9FAFB",
    "status-good": "#15803D",
    "status-good-bg": "#F0FDF4",
    "status-good-border": "#BBF7D0",
    "status-warning": "#B45309",
    "status-warning-bg": "#FFFBEB",
    "status-warning-border": "#FDE68A",
    "status-critical": "#B91C1C",
    "status-critical-bg": "#FEF2F2",
    "status-critical-border": "#FECACA",
    "status-info-bg": "#EFF6FF",
    "status-info-border": "#BFDBFE",
    "status-neutral-bg": "#F1F5F9",
    "status-neutral-border": "#CBD5E1",
    "status-running": "#14532D",
    "status-running-bg": "#DCFCE7",
    "status-running-border": "#86EFAC",
    "status-stopped": "#334155",
    "status-stopped-border": "#94A3B8",
    "status-stale": "#7C2D12",
    "status-stale-bg": "#FEF3C7",
    "control-start": "#1B7F3B",
    "control-stop": "#B3261E",
    "control-stop-border": "#7F1D1D",
    "control-clean": "#F2B01E",
    "control-clean-text": "#1A1A1A",
    "control-clean-border": "#92400E",
    "sidebar-control-icon": "#0F172A",
    "sidebar-control-hover": "#DBEAFE",
    "shadow-soft": "rgba(15, 23, 42, .04)",
    "shadow-control": "rgba(15, 23, 42, .28)",
    "transparent": "transparent",
    "chart-green": "#16A34A",
    "chart-purple": "#7C3AED",
    "chart-text": "#64748B",
    "chart-text-dark": "#E5EAF2",
    "chart-grid": "#E8EEF5",
    "chart-grid-dark": "#334155",
    "chart-warning-dark": "#FBBF24",
    "demo-panel": "#17324D",
    "demo-grid": "#69A3C4",
}

_COLOR_ROLES = {
    "app-bg": ("app-bg-light", "app-bg-dark"),
    "card-bg": ("surface-light", "surface-dark"),
    "text-main": ("text-light", "text-dark"),
    "text-secondary": ("secondary-light", "secondary-dark"),
    "border-color": ("border-light", "border-dark"),
    "sidebar-bg": "text-light",
    "sidebar-border": "sidebar-border",
    "sidebar-muted": "sidebar-muted",
    "sidebar-nav-bg": "text-light",
    "sidebar-nav-text": "surface-light",
    "sidebar-active-bg": "brand-blue-dark",
    "sidebar-active-text": "surface-light",
    "sidebar-active-border": "focus-border",
    "sidebar-nav-hover": "sidebar-hover",
    "brand-icon-bg": "brand-orange",
    "brand-icon-text": "text-light",
    "brand-subtitle": "sidebar-muted",
    "status-info-text": "brand-blue-dark",
    "status-good-text": "status-good",
    "status-warning-text": "status-warning",
    "status-critical-text": "status-critical",
    "status-neutral-text": "secondary-light",
    "metric-icon-bg": "status-info-bg",
    "metric-icon-text": "brand-blue",
    "sidebar-control-bg": "surface-light",
    "sidebar-control-border": "sidebar-control-icon",
    "sidebar-control-hover-border": "brand-blue-hover",
    "control-start-bg": "control-start",
    "control-start-text": "surface-light",
    "control-start-border": "control-start",
    "control-stop-bg": "control-stop",
    "control-stop-text": "surface-light",
    "control-stop-border": "control-stop-border",
    "control-clean-bg": "control-clean",
    "control-clean-text": "control-clean-text",
    "control-clean-border": "control-clean-border",
    "disabled-bg": "status-neutral-border",
    "disabled-text": "status-stopped",
    "disabled-border": "status-stopped-border",
    "radio-accent": "brand-blue-dark",
    "loop-running-text": "status-running",
    "loop-running-bg": "status-running-bg",
    "loop-running-border": "status-running-border",
    "loop-stopped-text": "status-stopped",
    "loop-stopped-bg": "border-light",
    "loop-stopped-border": "status-stopped-border",
    "loop-stale-text": "status-stale",
    "loop-stale-bg": "status-stale-bg",
    "loop-stale-border": "brand-orange",
    "shadow-soft": "shadow-soft",
    "shadow-control": "shadow-control",
}


def css_color_variables(dark: bool = False) -> str:
    declarations = [
        f"--palette-{name}: {value};" for name, value in COLOR_VALUES.items()
    ]
    for role, token in _COLOR_ROLES.items():
        if isinstance(token, tuple):
            token = token[1 if dark else 0]
        declarations.append(f"--{role}: var(--palette-{token});")
    return ":root { " + " ".join(declarations) + " }"


def chart_colors(dark: bool = False) -> dict[str, str]:
    if dark:
        return {
            "surface": COLOR_VALUES["surface-dark"],
            "text": COLOR_VALUES["chart-text-dark"],
            "title": COLOR_VALUES["chart-text-dark"],
            "grid": COLOR_VALUES["chart-grid-dark"],
            "warning": COLOR_VALUES["chart-warning-dark"],
        }
    return {
        "surface": COLOR_VALUES["surface-light"],
        "text": COLOR_VALUES["secondary-light"],
        "title": COLOR_VALUES["text-light"],
        "grid": COLOR_VALUES["chart-grid"],
        "warning": COLOR_VALUES["status-warning"],
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def add_alert(db, alert_type: str, severity: str, description: str, source: str) -> None:
    db.insert("alerts", {"timestamp": now_iso(), "alert_type": alert_type,
                         "severity": severity, "description": description,
                         "source": source})


def add_inspection(db, result: dict) -> int:
    inspection_id = db.insert("inspections", {
        "timestamp": result["timestamp"], "filename": result["filename"],
        "condition": result["condition"], "confidence": result["confidence"],
        "affected_area": result["affected_area"], "source": result["source"],
    })
    alert_map = {
        "Dust": ("Dust detected", "Warning", "Dust was detected; cleaning eligibility depends on the configured safety checks."),
        "Crack": ("Crack detected", "Critical", "Possible panel damage detected. Automatic cleaning is prohibited."),
        "Partial Shading": ("Partial shading detected", "Warning", "Partial shading detected. Automatic cleaning is prohibited."),
    }
    if result["condition"] in alert_map:
        alert_type, severity, description = alert_map[result["condition"]]
        add_alert(db, alert_type, severity, description, result["source"])
    return inspection_id


def dataframe(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records)


def metric_row(items: list[tuple[str, str, str]]) -> None:
    from ui.components import metric_cards
    metric_cards([
        {"label": label, "value": value, "unit": "", "icon": "•", "note": help_text}
        for label, value, help_text in items
    ])


def plot_readings(records: list[dict], y: str, title: str, color: str):
    if not records:
        st.info("No readings stored yet. The dashboard will add readings while it is open.")
        return
    chart = chart_colors(st.session_state.get("dark_mode", False))
    frame = dataframe(records).sort_values("timestamp")
    display_values = frame[y] * 1000 if y == "current" else frame[y]
    unit = {"voltage": "V", "current": "mA", "power": "W", "energy_wh": "Wh"}.get(y, "")
    figure = go.Figure(go.Scatter(
        x=frame["timestamp"], y=display_values, mode="lines",
        line=dict(color=color, width=2.2), name=title,
        hovertemplate=f"%{{x}}<br>%{{y:.3f}} {unit}<extra></extra>",
    ))
    figure.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        margin=dict(l=15, r=15, t=45, b=12), height=285,
        showlegend=False, hovermode="x unified",
        plot_bgcolor=chart["surface"],
        paper_bgcolor=chart["surface"],
        font=dict(family="Inter, sans-serif", color=chart["text"], size=11),
        title_font=dict(color=chart["title"]),
        xaxis=dict(showgrid=False, title=None, tickformat="%b %d · %H:%M"),
        yaxis=dict(title=unit, gridcolor=chart["grid"], zeroline=False),
    )
    figure.update_xaxes(title_font_color=chart["text"], tickfont_color=chart["text"])
    figure.update_yaxes(title_font_color=chart["text"], tickfont_color=chart["text"])
    with st.container(border=True):
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def latest(db, table: str) -> dict | None:
    rows = db.records(table, limit=1)
    return rows[0] if rows else None


def simulated_cleaning_images(before: Image.Image | None) -> tuple[Image.Image, Image.Image]:
    if before is None:
        before = Image.new("RGB", (480, 300), COLOR_VALUES["demo-panel"])
        draw_before = ImageDraw.Draw(before)
        for x in range(0, 480, 60):
            draw_before.line((x, 0, x, 300), fill=COLOR_VALUES["demo-grid"], width=2)
        for y in range(0, 300, 50):
            draw_before.line((0, y, 480, y), fill=COLOR_VALUES["demo-grid"], width=2)
        draw_before.text((14, 12), "DEMO PANEL IMAGE", fill=COLOR_VALUES["surface-light"])
    after = ImageEnhance.Brightness(before.convert("RGB")).enhance(1.08)
    ImageDraw.Draw(after).rectangle((0, 0, after.width, 30), fill=COLOR_VALUES["status-running"])
    ImageDraw.Draw(after).text(
        (10, 8), "SIMULATED AFTER CLEANING", fill=COLOR_VALUES["surface-light"]
    )
    return before.copy(), after
