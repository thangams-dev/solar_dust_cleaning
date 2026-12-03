import streamlit as st

from ui.components import section_header


def render(config, db, simulator, hardware=None):
    section_header("Settings", "Hardware settings are not owned by the dashboard.")
    st.info("Hardware is controlled by full_loop.py, see the Control page.")
    appearance = st.selectbox(
        "Dashboard theme",
        ["Light", "Dark"],
        index=0 if st.session_state.get("appearance_preference", "Light") == "Light" else 1,
    )

    with st.expander("Demo controls"):
        st.caption("Resetting demo state preserves all historical records.")
        if st.button("Reset Demo State"):
            simulator.set_scenario("Normal")
            st.session_state.demo_scenario = "Normal"
            st.session_state.demo_fault = ""
            st.session_state.panel_condition = (
                "Normal" if config.operating_mode == "Demo Mode" else "Unknown"
            )
            st.session_state.cleaning_status = "Idle"
            st.session_state.last_inspection = None
            st.session_state.cleaning_progress = 0
            st.session_state.last_cleaning_area = None
            st.session_state.cleaning_images = None
            st.success("Demo state reset; stored history was preserved.")
        st.caption(
            f"Database · `{config.database_path}` · Images · `{config.image_directory}`"
        )
        if st.checkbox("I understand this permanently deletes DEMO / SIMULATED records"):
            if st.button("Clear Demo Data", type="secondary"):
                db.clear_demo_data()
                st.success("Demo records deleted. Hardware records were preserved.")
