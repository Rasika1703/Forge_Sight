from __future__ import annotations

import os
import platform
import sys

import streamlit as st

from utils import common, paths, metrics_service, model_service

common.bootstrap(
    active="Settings",
    title="System Configuration",
    subtitle="Manage model configuration, application preferences and system information.",
)

tab_model, tab_dataset, tab_training, tab_app, tab_system = st.tabs(
    ["Model Settings", "Dataset Settings", "Training Settings", "Application Settings", "System Information"]
)

run = metrics_service.latest_run()
model_status = model_service.get_status()

with tab_model:
    st.markdown('<div class="fs-section-title">Model Settings</div>', unsafe_allow_html=True)
    ckpt = metrics_service.best_checkpoint_path(run) if run else None
    st.text_input("Model checkpoint path", value=str(ckpt) if ckpt else "No checkpoint found", disabled=True)
    cfg = (run.summary or {}).get("config", {}) if run and run.summary else {}
    st.text_input("Class names", value=", ".join(model_status.class_names) if model_status.class_names
                  else "robot arm, gripper, robot base (default)", disabled=True)
    st.number_input("Default confidence threshold", min_value=0.05, max_value=0.95, value=0.3, step=0.05,
                     key="settings_conf_thr")
    st.caption("These values are read-only here (sourced from the active run's summary.json). "
               "Changing the checkpoint used requires training a new run.")

with tab_dataset:
    st.markdown('<div class="fs-section-title">Dataset Settings</div>', unsafe_allow_html=True)
    st.text_input("Dataset directory", value=str(paths.data_synth_dir() or "not found"), disabled=True)
    st.text_input("Annotation path", value=str(paths.coco_path() or "not found"), disabled=True)
    st.text_input("Image directory", value=str(paths.images_dir() or "not found"), disabled=True)
    st.caption("To point ForgeSight at a different dataset, set the FORGESIGHT_PROJECT_ROOT "
               "environment variable before launching Streamlit.")

with tab_training:
    st.markdown('<div class="fs-section-title">Training Settings (active run)</div>', unsafe_allow_html=True)
    if cfg:
        c1, c2 = st.columns(2)
        with c1:
            st.text_input("Epochs", value=str(cfg.get("epochs", "—")), disabled=True)
            st.text_input("Base channels", value=str(cfg.get("base_channels", "—")), disabled=True)
        with c2:
            st.text_input("Batch size", value=str(cfg.get("batch_size", "—")), disabled=True)
            st.text_input("Patience", value=str(cfg.get("patience", "—")), disabled=True)
    else:
        st.markdown('<div class="fs-card">No run configuration recorded yet.</div>', unsafe_allow_html=True)
    st.caption("To start a new run with different settings, use the Training Runs page.")

with tab_app:
    st.markdown('<div class="fs-section-title">Application Settings</div>', unsafe_allow_html=True)
    st.text_input("Application name", value="ForgeSight", disabled=True)
    st.text_input("Theme", value="Charcoal / warm-neutral (fixed)", disabled=True)
    st.text_input("Application version", value="0.1.0", disabled=True)
    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="fs-section-title">AI Assistant (optional)</div>', unsafe_allow_html=True)
    key_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
    st.caption("Status: " + ("Key detected in environment" if key_set else "No ANTHROPIC_API_KEY set"))
    new_key = st.text_input("ANTHROPIC_API_KEY (session only, not persisted to disk)", type="password")
    if st.button("Apply key for this session"):
        if new_key:
            os.environ["ANTHROPIC_API_KEY"] = new_key
            st.success("Key applied for this session. It is not written to disk.")
        else:
            st.warning("Enter a key first.")

with tab_system:
    st.markdown('<div class="fs-section-title">System Information</div>', unsafe_allow_html=True)
    st.text_input("Python version", value=platform.python_version(), disabled=True)
    try:
        import torch
        torch_version = torch.__version__
        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None"
    except Exception:
        torch_version = "Not installed"
        cuda_available = False
        gpu_name = "N/A"
    st.text_input("PyTorch version", value=torch_version, disabled=True)
    st.text_input("Device availability", value=("CUDA (GPU)" if cuda_available else "CPU only"), disabled=True)
    st.text_input("GPU information", value=gpu_name, disabled=True)
    st.text_input("Platform", value=platform.platform(), disabled=True)
    st.text_input("Project root detected", value=str(paths.PROJECT_ROOT or "not found"), disabled=True)
