import time
from pathlib import Path
from glob import glob

import streamlit as st

from core.loop_manager import clean_now, log_tail, remove_stale_pid, start, status, stop


PRESETS = {
    "Normal": (300, 1800),
    "Demo": (5, 60),
    "Custom": (300, 1800),
}


def _format_status() -> dict:
    return status()


@st.fragment(run_every=5)
def render() -> None:
    st.caption("Refresh interval · 5 seconds")
    current = _format_status()
    state = current["state"]

    if state == "running":
        st.session_state.control_was_running = True

    if "control_was_running" not in st.session_state:
        st.session_state.control_was_running = state == "running"
    if "control_stop_pressed" not in st.session_state:
        st.session_state.control_stop_pressed = False

    if st.session_state.control_was_running and state != "running" and not st.session_state.control_stop_pressed:
        st.warning("Full loop exited unexpectedly.")
        tail = log_tail(15)
        if tail:
            st.code(tail, language="text")
    elif state != "running":
        st.session_state.control_stop_pressed = False

    cards = st.columns(4)
    with cards[0]:
        st.caption("Loop")
        status_class = (
            "loop-running" if state == "running"
            else "loop-stale" if state in {"stale", "crashed"}
            else "loop-stopped"
        )
        st.markdown(
            f'<span class="loop-status {status_class}">{state.upper()}</span>',
            unsafe_allow_html=True,
        )
    cards[1].metric("PID", str(current["pid"]) if current["pid"] else "—")
    cards[2].metric(
        "Uptime",
        f"{current['uptime']} s" if current["uptime"] is not None else "—",
    )
    loop_status = current["status"]
    cards[3].metric("Mode", str(loop_status.get("mode", "—")).upper())
    if loop_status.get("test_image"):
        st.caption(f"Test image · {loop_status['test_image']}")

    details = st.columns(2)
    details[0].write(f"**Last decision:** {loop_status.get('decision', '—')}")
    details[0].write(f"**p_dusty:** {loop_status.get('p_dusty', '—')}")
    details[1].write(f"**Last clean:** {loop_status.get('last_clean_time', '—')}")
    outcome = loop_status.get("last_clean_outcome", "—")
    if outcome and str(outcome).startswith(("REJECT,COOLDOWN", "REJECT,LIMIT")):
        details[1].warning(outcome)
    else:
        details[1].write(f"**Outcome:** {outcome}")

    if state == "stale":
        if st.button("Delete stale PID file", type="secondary"):
            st.info(remove_stale_pid())
            st.rerun()

    preset = st.radio("Preset", list(PRESETS), horizontal=True)
    if preset == "Custom":
        interval = st.number_input("Interval (seconds)", min_value=2, max_value=3600,
                                   value=300, step=1)
        cooldown = st.number_input("Cooldown (seconds)", min_value=60, max_value=86400,
                                   value=1800, step=60)
    else:
        interval, cooldown = PRESETS[preset]
        st.caption(f"Interval · {interval}s · Cooldown · {cooldown}s")
        if preset == "Demo":
            st.info("Demo preset: the loop uses demo firmware and automatically stops after 10 minutes.")

    mode = st.toggle("Live mode", value=False)
    mode_name = "Live" if mode else "Dry"
    image_path = None
    if not mode:
        photos = []
        project_root = Path(__file__).resolve().parents[2]
        for folder in ("outdoor2_heavy", "outdoor2_clean"):
            for pattern in ("*.jpg", "*.jpeg", "*.png"):
                photos.extend(glob(str(project_root / "own_photos" / "outdoor" / folder / pattern)))
        photos = sorted(set(photos))[:50]
        choices = ["None (use camera)", *photos]
        selected_image = st.selectbox("Test image (dry run, no camera)", choices)
        if selected_image != "None (use camera)":
            image_path = selected_image
    with st.container(key="control-actions"):
        controls = st.columns(3)
        if controls[0].button("Start", type="secondary", disabled=state == "running"):
            st.session_state.control_stop_pressed = False
            st.session_state.control_was_running = False
            result = start(mode_name, int(interval), int(cooldown), preset=preset,
                           image_path=image_path)
            if result["ok"]:
                st.success(f"Full loop started (PID {result['pid']}).")
                st.session_state.control_was_running = True
            else:
                st.error(result["error"])
            st.rerun()
        if controls[1].button("Stop", disabled=state != "running"):
            st.session_state.control_stop_pressed = True
            result = stop()
            if result["ok"]:
                st.success(result["message"])
            else:
                st.warning(result["error"])
            st.rerun()

        confirmed = st.checkbox("I confirm the manual clean")
        if controls[2].button("Clean Now", disabled=state != "running"):
            if not confirmed:
                st.warning("Confirmation is required.")
            else:
                if mode_name == "Dry":
                    st.info("Dry run, nothing will move.")
                else:
                    st.caption("Skips the AI, but still obeys the firmware cooldown and limit.")
                result = clean_now()
                if result["ok"]:
                    st.success(result["message"])
                else:
                    st.error(result["error"])

    with st.expander("Loop log · last 30 lines"):
        log = log_tail(30)
        st.code(log if log else "No loop log available.", language="text")

    time.sleep(0)
