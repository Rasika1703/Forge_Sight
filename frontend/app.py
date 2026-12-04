"""ForgeSight — entry point.

Launch with:  streamlit run frontend/app.py

This file only sets global config and immediately routes to the Overview
page, which (like every other page) lives under pages/ so the custom
sidebar/header in components/ can be shared identically everywhere.
"""
import streamlit as st

st.set_page_config(
    page_title="ForgeSight — Intelligent Vision & Robotics",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.switch_page("pages/1_Overview.py")
