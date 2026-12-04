"""Left sidebar: ForgeSight branding and custom page navigation."""
from __future__ import annotations

import streamlit as st
from textwrap import dedent

LOGO_SVG = """
<svg class="fs-logo-mark" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <polygon points="16,2 29,9 29,23 16,30 3,23 3,9" fill="none" stroke="#D68B62" stroke-width="1.6"/>
  <polygon points="16,9 22.5,12.8 22.5,19.2 16,23 9.5,19.2 9.5,12.8" fill="#D68B62" opacity="0.85"/>
  <circle cx="16" cy="16" r="2.4" fill="#171719"/>
</svg>
"""

NAV_ITEMS = [
    ("Overview", "pages/1_Overview.py", "▢"),
    ("Dataset Explorer", "pages/2_Dataset_Explorer.py", "▦"),
    ("Training Runs", "pages/3_Training_Runs.py", "📈"),
    ("Model Predictions", "pages/4_Model_Predictions.py", "🎯"),
    ("AI Audit", "pages/5_AI_Audit.py", "🛡"),
    ("Settings", "pages/6_Settings.py", "⚙"),
]


def render(active: str) -> None:
    with st.sidebar:
        logo_html = f"""
<div class="fs-logo">
  {LOGO_SVG}
  <div>
    <div class="fs-logo-text">FORGESIGHT</div>
    <div class="fs-logo-sub">Vision &amp; Robotics</div>
  </div>
</div>
"""
        st.markdown(dedent(logo_html), unsafe_allow_html=True)

        for label, page_path, icon in NAV_ITEMS:
            st.page_link(
                page_path,
                label=f"{icon}  {label}",
                use_container_width=True,
            )

        st.markdown(
            """
<div class="fs-divider"></div>
<div class="fs-sidebar-footer">
  <b style="color:#F4F1EB;">ForgeSight</b><br/>
  Intelligent Vision &amp; Robotics<br/>
  v0.1.0 &middot; local build
</div>
""",
            unsafe_allow_html=True,
        )
