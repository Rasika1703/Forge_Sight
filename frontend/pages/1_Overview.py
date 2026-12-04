from __future__ import annotations

import streamlit as st

from utils import common, data_loader, metrics_service, model_service
from components import metric_cards, charts

common.bootstrap(
    active="Overview",
    title="Welcome to ForgeSight",
    subtitle="Monitor training, explore results and analyse model performance.",
)

summary = data_loader.get_dataset_summary()
run = metrics_service.latest_run()
model_status = model_service.get_status()

# ---------------------------------------------------------------- metric cards
dataset_size = f"{summary.n_images:,} images" if summary else "No dataset found"
total_epochs = f"{run.summary.get('epochs_run', run.n_epochs_logged)}" if run and run.summary else (
    f"{run.n_epochs_logged}" if run else "—")
latest_run_name = run.name if run else "No run logged"
ckpt = metrics_service.best_checkpoint_path(run) if run else None
ckpt_label = ckpt.name if ckpt else "Not found"

metric_cards.metric_row([
    {"label": "Dataset Size", "value": dataset_size,
     "delta": f"{summary.n_annotations:,} annotations" if summary else None, "delta_dir": "flat"},
    {"label": "Total Epochs", "value": total_epochs,
     "delta": f"run: {latest_run_name}" if run else None, "delta_dir": "flat"},
    {"label": "Latest Run", "value": latest_run_name,
     "delta": (run.summary.get("stop_reason", "") if run and run.summary else None), "delta_dir": "flat"},
    {"label": "Model Checkpoint", "value": ckpt_label,
     "delta": (f"{metrics_service.checkpoint_size_mb(ckpt)} MB" if ckpt else "train a model to create one"),
     "delta_dir": "up" if ckpt else "flat"},
])

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- training performance + class distribution
left, right = st.columns([3, 2])

with left:
    st.markdown('<div class="fs-section-title">Training Performance</div>', unsafe_allow_html=True)
    if run and run.has_metrics:
        rows = metrics_service.load_metrics(run)
        epochs = [r["epoch"] for r in rows]
        train_loss = [r.get("train_total") for r in rows]
        val_loss = [r.get("val_total") for r in rows]
        st.markdown(
            '<div class="fs-section-sub">Train vs. validation loss, logged by train.py every epoch.</div>',
            unsafe_allow_html=True)
        st.plotly_chart(charts.loss_curve(epochs, train_loss, val_loss), use_container_width=True)

        map50 = [r.get("val_map50") for r in rows]
        map5095 = [r.get("val_map50_95") for r in rows]
        st.plotly_chart(charts.map_curve(epochs, map50, map5095), use_container_width=True)
    else:
        st.markdown(
            '<div class="fs-card">No training run with logged metrics was found under <code>runs/</code>. '
            'Start a run from the Training Runs page.</div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown('<div class="fs-section-title">Class Distribution</div>', unsafe_allow_html=True)
    dist = data_loader.class_distribution()
    if dist:
        st.markdown(
            '<div class="fs-section-sub">Annotation count per class, from the real COCO annotation file.</div>',
            unsafe_allow_html=True)
        st.plotly_chart(charts.class_donut(list(dist.keys()), list(dist.values())), use_container_width=True)
    else:
        st.markdown('<div class="fs-card">No dataset annotations found.</div>', unsafe_allow_html=True)

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- recent predictions + model health
left2, right2 = st.columns([3, 2])

with left2:
    st.markdown('<div class="fs-section-title">Recent Predictions</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="fs-section-sub">Run a detection in Vision Inspection Studio to populate this feed '
        'with real, model-produced bounding boxes and confidence scores — nothing is shown here until '
        'you do.</div>',
        unsafe_allow_html=True,
    )
    hist = st.session_state.get("prediction_history", [])
    if hist:
        cols = st.columns(min(3, len(hist)))
        for col, item in zip(cols, hist[-3:][::-1]):
            with col:
                st.image(item["annotated_path"], use_column_width=True)
                st.caption(f"{item['filename']} · {len(item['detections'])} detections")
    else:
        st.markdown('<div class="fs-card">No predictions run yet this session.</div>', unsafe_allow_html=True)

with right2:
    st.markdown('<div class="fs-section-title">Model Health</div>', unsafe_allow_html=True)
    checks = [
        ("Dataset validation", summary is not None,
         "COCO file loaded and parsed" if summary else "No data_synth/annotations.json found"),
        ("Checkpoint availability", ckpt is not None,
         ckpt.name if ckpt else "No best.pt / last.pt under runs/"),
        ("Model loading status", model_status.torch_available and model_status.checkpoint_found,
         "Ready to load" if (model_status.torch_available and model_status.checkpoint_found)
         else ("PyTorch not installed" if not model_status.torch_available else "No checkpoint to load")),
        ("Inference readiness", model_status.torch_available and model_status.checkpoint_found,
         "Vision Inspection Studio can run live inference" if (model_status.torch_available and model_status.checkpoint_found)
         else "Not ready — see above"),
    ]
    for label, ok, note in checks:
        badge_kind = "success" if ok else "warning"
        badge_text = "OK" if ok else "Action needed"
        st.markdown(
            f"""
            <div class="fs-card" style="margin-bottom:10px;">
              <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:13.5px;">{label}</span>
                {metric_cards.badge(badge_text, badge_kind)}
              </div>
              <div style="font-size:11.5px; color:#AAA6A0; margin-top:4px;">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center; font-size:12px; color:#AAA6A0;">ForgeSight | AI Vision Platform</div>',
    unsafe_allow_html=True,
)
