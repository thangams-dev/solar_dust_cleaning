import streamlit as st

from ui.components import section_header


def render(db, config, hardware=None):
    section_header("AI inspection", "Hardware inspection is controlled by the loop.")
    st.info("Hardware is controlled by full_loop.py, see the Control page.")
