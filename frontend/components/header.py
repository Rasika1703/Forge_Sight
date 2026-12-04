"""Top bar: page heading/subtitle on the left, search + status + profile on the right."""
from __future__ import annotations

import streamlit as st

USER_NAME = "Rasika Gawade"
USER_INITIALS = "RG"
USER_ROLE = "Vision Engineer"


def render(title: str, subtitle: str, system_ok: bool = True) -> None:
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f'<div class="fs-page-title">{title}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="fs-page-subtitle">{subtitle}</div>', unsafe_allow_html=True)
    with right:
        status_color = "#76A88A" if system_ok else "#C96A5E"
        status_text = "All systems operational" if system_ok else "Attention needed"
        st.markdown(
            f"""
            <div style="display:flex; justify-content:flex-end; align-items:center; gap:18px; margin-top:4px;">
              <div style="font-size:12px; color:#AAA6A0; display:flex; align-items:center; gap:6px;">
                <span style="width:7px;height:7px;border-radius:50%;background:{status_color};display:inline-block;"></span>
                {status_text}
              </div>
              <div class="fs-profile">
                <div class="fs-avatar">{USER_INITIALS}</div>
                <div>
                  <div class="fs-profile-name">{USER_NAME}</div>
                  <div class="fs-profile-role">{USER_ROLE}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('<div class="fs-topbar"></div>', unsafe_allow_html=True)
