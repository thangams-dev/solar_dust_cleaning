import streamlit as st

from core.data_files import log_banners, tail_log


def _show_banners(text: str) -> None:
    for banner in log_banners(text):
        if banner["level"] == "error":
            st.error(banner["message"])
        else:
            st.warning(banner["message"])


def render() -> None:
    st.title("Logs")
    text = tail_log(lines=200)
    _show_banners(text)
    filter_text = st.text_input("Filter log text")
    lines = text.splitlines()
    if filter_text:
        lines = [
            line for line in lines
            if filter_text.casefold() in line.casefold()
        ]
    filtered_text = "\n".join(lines)
    if filtered_text:
        st.code(filtered_text, language="text")
    else:
        st.info("no data yet")
    st.download_button(
        "Download log",
        data=text,
        file_name="loop.log",
        mime="text/plain",
        disabled=not bool(text),
    )
