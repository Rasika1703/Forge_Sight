"""Shared page bootstrap: page config, global CSS, sidebar, header.
Call ``bootstrap(...)`` as the first thing in every page script."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from components import sidebar, header

_CSS_PATH = Path(__file__).resolve().parents[1] / "styles" / "theme.css"


@st.cache_data
def _read_css() -> str:
    return _CSS_PATH.read_text()


def bootstrap(active: str, title: str, subtitle: str, system_ok: bool = True) -> None:
    st.set_page_config(
        page_title=f"ForgeSight — {active}",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"<style>{_read_css()}</style>", unsafe_allow_html=True)
    sidebar.render(active)
    header.render(title, subtitle, system_ok=system_ok)
