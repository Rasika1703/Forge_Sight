from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from utils import common, model_service, paths
from components import detection_viewer, metric_cards

common.bootstrap(
    active="Model Predictions",
    title="Vision Inspection Studio",
    subtitle="Upload images and analyse robot arm detections using your trained model.",
)

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

status = model_service.get_status()

col_left, col_center, col_right = st.columns([1.1, 2, 1.1])

# ---------------------------------------------------------------- LEFT: image input
with col_left:
    st.markdown('<div class="fs-section-title">Image Input</div>', unsafe_allow_html=True)
    st.markdown('<div class="fs-section-sub">Supported formats: JPG, PNG, BMP</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Drag and drop or browse", type=["jpg", "jpeg", "png", "bmp"],
                                 label_visibility="collapsed")
    score_thr = st.slider("Confidence threshold", 0.05, 0.95, 0.3, 0.05)

    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.session_state["current_image"] = image_bgr
        st.session_state["current_filename"] = uploaded.name
        h, w = image_bgr.shape[:2]
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)
        st.caption(f"{uploaded.name} · {w}×{h}px")

    if not status.torch_available:
        st.markdown('<div class="fs-card">PyTorch is not installed here — inference is disabled until '
                    'requirements.txt is installed.</div>', unsafe_allow_html=True)
    elif not status.checkpoint_found:
        st.markdown('<div class="fs-card">No trained checkpoint found yet. Train a model on the '
                    'Training Runs page first.</div>', unsafe_allow_html=True)

    run_clicked = st.button("Run Detection", use_container_width=True,
                             disabled=("current_image" not in st.session_state))

# ---------------------------------------------------------------- run inference
result = st.session_state.get("last_result")
if run_clicked and "current_image" in st.session_state:
    with st.spinner("Running inference..."):
        result = model_service.run_inference(st.session_state["current_image"], score_thr=score_thr)
    st.session_state["last_result"] = result
    if result["ok"]:
        img = st.session_state["current_image"]
        boxes = [d["bbox_xyxy"] for d in result["detections"]]
        labels = [d["class_name"] for d in result["detections"]]
        scores = [d["score"] for d in result["detections"]]
        annotated = detection_viewer.draw_annotations(img, boxes, labels, scores)
        out_dir = Path("/tmp/forgesight_predictions")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"annotated_{int(time.time())}.png"
        cv2.imwrite(str(out_path), annotated)
        st.session_state["annotated_image"] = annotated
        st.session_state["annotated_path"] = str(out_path)
        st.session_state["prediction_history"].append({
            "filename": st.session_state["current_filename"],
            "annotated_path": str(out_path),
            "detections": result["detections"],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

# ---------------------------------------------------------------- CENTER: detection workspace
with col_center:
    st.markdown('<div class="fs-section-title">Detection Workspace</div>', unsafe_allow_html=True)
    if "current_image" not in st.session_state:
        st.markdown('<div class="fs-card">Upload an image on the left to begin.</div>', unsafe_allow_html=True)
    else:
        view = st.radio("View", ["Annotated", "Original"], horizontal=True, label_visibility="collapsed")
        if view == "Original" or "annotated_image" not in st.session_state:
            st.image(cv2.cvtColor(st.session_state["current_image"], cv2.COLOR_BGR2RGB),
                      use_column_width=True)
        else:
            st.image(cv2.cvtColor(st.session_state["annotated_image"], cv2.COLOR_BGR2RGB),
                      use_column_width=True)

        if result and not result["ok"]:
            st.warning(result["message"])
        elif result and result["ok"]:
            st.caption(result["message"])
            with open(st.session_state["annotated_path"], "rb") as f:
                st.download_button("Download annotated image", f, file_name="forgesight_annotated.png",
                                   use_container_width=True)

# ---------------------------------------------------------------- RIGHT: results
with col_right:
    st.markdown('<div class="fs-section-title">Detection Results</div>', unsafe_allow_html=True)
    if result and result["ok"]:
        dets = result["detections"]
        n_arm = sum(1 for d in dets if d["class_name"] == "robot arm")
        n_grip = sum(1 for d in dets if d["class_name"] == "gripper")
        metric_cards.metric_row([
            {"label": "Total Detections", "value": str(len(dets))},
            {"label": "Robot Arm", "value": str(n_arm)},
        ])
        metric_cards.metric_row([
            {"label": "Gripper", "value": str(n_grip)},
            {"label": "Inference Time", "value": f"{result.get('inference_time_s', 0)}s"},
        ])
        st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            st.markdown(
                f"""
                <div class="fs-card" style="margin-bottom:8px;">
                  <b>{d['class_name']}</b> {metric_cards.badge(f"{d['score']*100:.1f}%", "accent")}
                  <div style="font-size:11px; color:#AAA6A0; margin-top:4px;">
                  box: [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if not dets:
            st.markdown('<div class="fs-card">No objects detected above the confidence threshold.</div>',
                        unsafe_allow_html=True)
    else:
        st.markdown('<div class="fs-card">Run a detection to see results here.</div>', unsafe_allow_html=True)

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">Prediction History</div>', unsafe_allow_html=True)
history = st.session_state["prediction_history"]
if history:
    cols = st.columns(4)
    for i, item in enumerate(reversed(history[-8:])):
        with cols[i % 4]:
            st.image(item["annotated_path"], use_column_width=True)
            st.caption(f"{item['filename']} · {item['timestamp']}")
            st.caption(f"{len(item['detections'])} detections")
else:
    st.markdown('<div class="fs-card">No predictions processed yet this session.</div>', unsafe_allow_html=True)
