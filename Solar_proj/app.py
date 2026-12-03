import os
import time
from datetime import datetime

import streamlit as st

from core.data_files import ROOT, captures_path
from core.loop_manager import set_paths
from ui import control, history, live, logs, model
from ui.theme import dashboard_css


SHOW_LEGACY_PAGES = False
if os.environ.get("SOLAR_LEGACY") == "1":
    SHOW_LEGACY_PAGES = True

PAGES = {
    "Control": "▶",
    "Live": "◉",
    "History": "▤",
    "Model": "◎",
    "Logs": "⚑",
}

LEGACY_PAGES = {
    "Overview": "⌂",
    "Live Monitoring": "◉",
    "AI Inspection": "◎",
    "Automatic Cleaning": "↻",
    "Historical Data": "▤",
    "Alerts & Logs": "⚑",
    "System Status": "◇",
    "Settings": "⚙",
}

PAGE_META = {
    "Overview": ("Solar operations overview", "Live energy generation, panel condition, cleaning readiness, and device health."),
    "Live Monitoring": ("Live monitoring", "Electrical measurements and trends from the selected data source."),
    "AI Inspection": ("AI panel inspection", "Inspect an uploaded or captured panel image and review the reported condition."),
    "Automatic Cleaning": ("Automatic cleaning", "Review cleaning eligibility and control the safety-checked cleaning workflow."),
    "Historical Data": ("Historical data", "Explore saved readings, inspections, and cleaning records."),
    "Alerts & Logs": ("Alerts & logs", "Review system events, acknowledge alerts, and archive resolved items."),
    "System Status": ("System status", "Check current device connections and application health."),
    "Settings": ("Settings", "Configure operating mode, devices, inspection, cleaning, storage, and appearance."),
}


def _initialize_legacy() -> None:
    if "config" in st.session_state:
        return
    from core.config import AppConfig, ensure_directories
    from database.db_manager import DatabaseManager
    from simulation.sensor_simulator import SensorSimulator

    st.session_state.config = AppConfig()
    ensure_directories(st.session_state.config)
    st.session_state.db = DatabaseManager(st.session_state.config.database_path)
    previous_demo = st.session_state.db.records(
        "readings", limit=1, where="source LIKE 'Demo%'"
    )
    previous_hardware = st.session_state.db.records(
        "readings", limit=1, where="source = 'Hardware'"
    )
    demo_energy = float(previous_demo[0]["energy_wh"]) if previous_demo else 0.0
    st.session_state.simulator = SensorSimulator(initial_energy_wh=demo_energy)
    st.session_state.hardware_energy_wh = (
        float(previous_hardware[0]["energy_wh"]) if previous_hardware else 0.0
    )
    st.session_state.previous_hardware_reading = None
    st.session_state.started_at = time.monotonic()
    latest_inspections = st.session_state.db.records(
        "inspections", limit=1, where="source = 'Demo AI (simulated)'"
    )
    latest_cleanings = st.session_state.db.records(
        "cleanings", limit=1, where="source = 'Demo (simulated)'"
    )
    st.session_state.last_inspection = latest_inspections[0] if latest_inspections else None
    st.session_state.panel_condition = (
        latest_inspections[0]["condition"] if latest_inspections else "Normal"
    )
    st.session_state.cleaning_status = "Idle"
    if latest_cleanings:
        latest_cleaning = latest_cleanings[0]
        cleaning_is_current = (
            not latest_inspections
            or latest_cleaning["timestamp"] >= latest_inspections[0]["timestamp"]
        )
        if cleaning_is_current:
            st.session_state.cleaning_status = latest_cleaning["status"]
        if cleaning_is_current and "Completed" in latest_cleaning["status"]:
            st.session_state.panel_condition = latest_cleaning["after_condition"]
            st.session_state.last_cleaning_area = (
                latest_cleaning["before_area"], latest_cleaning["after_area"]
            )
    st.session_state.demo_scenario = "Normal"
    st.session_state.hardware_status = {}
    st.session_state.dark_mode = False


def _page_header(name: str, config) -> None:
    from ui.components import status_badge

    title, description = PAGE_META[name]
    with st.container():
        left, right = st.columns([1.5, 1], vertical_alignment="center")
        with left:
            st.markdown(
                f'<div class="top-header-copy"><h1>{title}</h1>'
                f'<p>{description}</p></div>',
                unsafe_allow_html=True,
            )
        with right:
            status_badge("HARDWARE OWNER · full_loop.py")
            st.caption(datetime.now().astimezone().strftime("%b %d · %H:%M:%S"))


def _store_reading(data: dict, source: str) -> None:
    from ui.common import now_iso

    st.session_state.db.insert("readings", {
        "timestamp": data.get("timestamp") or now_iso(),
        "voltage": float(data["voltage"]),
        "current": float(data["current"]),
        "power": float(data["power"]),
        "energy_wh": float(data["energy_wh"]),
        "source": source,
    })


def _update_demo() -> None:
    from ui.cleaning import advance_demo_cleaning

    fault = st.session_state.get("demo_fault", "")
    now = time.monotonic()
    last_sample = st.session_state.get("last_demo_sample_time")
    if (
        fault != "Sensor Disconnected"
        and (
            last_sample is None
            or now - last_sample >= st.session_state.config.sampling_interval
        )
    ):
        data = st.session_state.simulator.reading()
        data["timestamp"] = datetime.now().astimezone().isoformat()
        _store_reading(data, "Demo (simulated)")
        st.session_state.last_demo_sample_time = now
    advance_demo_cleaning(st.session_state.db)
    st.session_state.hardware_status = {
        "esp32": "Disconnected (demo scenario)" if fault == "ESP32 Disconnected" else "Simulated",
        "sensor": "Disconnected (demo scenario)" if fault == "Sensor Disconnected" else "Simulated",
        "webcam": "Available on request",
        "servo": "Simulated",
    }


def _render_legacy_page(name: str) -> None:
    from ui import alerts_logs, ai_inspection, automatic_cleaning, historical_data
    from ui import live_monitoring, overview, settings, system_status

    config = st.session_state.config
    db = st.session_state.db
    simulator = st.session_state.simulator
    _page_header(name, config)
    if config.operating_mode == "Demo Mode":
        _update_demo()
    handlers = {
        "Overview": lambda: overview.render(db, config, simulator, None),
        "Live Monitoring": lambda: live_monitoring.render(db, config, None),
        "AI Inspection": lambda: ai_inspection.render(db, config, None),
        "Automatic Cleaning": lambda: automatic_cleaning.render(db, config, None),
        "Historical Data": lambda: historical_data.render(db, config),
        "Alerts & Logs": lambda: alerts_logs.render(db),
        "System Status": lambda: system_status.render(db, config, None),
        "Settings": lambda: settings.render(config, db, simulator, None),
    }
    handlers[name]()


def main() -> None:
    st.set_page_config(
        page_title="Solar Dashboard",
        page_icon="☀",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.session_state.setdefault("dark_mode", False)
    st.markdown(dashboard_css(st.session_state.dark_mode), unsafe_allow_html=True)
    page_options = dict(PAGES)
    if SHOW_LEGACY_PAGES:
        page_options.update(LEGACY_PAGES)

    with st.sidebar:
        st.markdown(
            '<div class="brand-mark"><div class="brand-icon">☀</div><div>'
            '<div class="brand-name">SOLAR AI</div>'
            '<div class="brand-subtitle">Solar Monitoring System</div></div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            list(page_options),
            format_func=lambda value: f"{page_options[value]}  {value}",
            key="navigation",
        )
        if SHOW_LEGACY_PAGES and page in LEGACY_PAGES:
            _initialize_legacy()
        st.toggle("Dark mode", key="dark_mode")
        st.caption("Refresh interval · 5 seconds")
        if page in LEGACY_PAGES and "simulator" in st.session_state:
            if st.button("Reset Demo State", width="stretch"):
                st.session_state.simulator.set_scenario("Normal")
                st.session_state.panel_condition = (
                    "Normal"
                    if st.session_state.config.operating_mode == "Demo Mode"
                    else "Unknown"
                )
                st.session_state.cleaning_status = "Idle"
                st.session_state.cleaning_progress = 0
                st.session_state.demo_scenario = "Normal"
                st.session_state.demo_fault = ""
                st.session_state.last_inspection = None
                st.session_state.last_cleaning_area = None
                st.session_state.cleaning_images = None
                st.success("Demo state reset; history was preserved.")

    if page == "Control":
        set_paths(ROOT, captures_path())
        control.render()
    elif page == "Live":
        live.render()
    elif page == "History":
        history.render()
    elif page == "Model":
        model.render()
    elif page == "Logs":
        logs.render()
    else:
        _initialize_legacy()
        _render_legacy_page(page)


if __name__ == "__main__":
    main()
