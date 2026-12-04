from __future__ import annotations

import subprocess
import sys

import streamlit as st

from utils import common, metrics_service, data_loader, paths
from components import charts, metric_cards

common.bootstrap(
    active="Training Runs",
    title="Training Center",
    subtitle="Track experiments, monitor learning progress and inspect model checkpoints.",
)

runs = metrics_service.list_runs()

if not runs:
    st.markdown(
        '<div class="fs-card">No training runs were found under <code>runs/</code>. '
        'Start one below, or run <code>python train.py --coco data_synth/annotations.json '
        '--images data_synth/images --run-name my_run --epochs 40</code> from the project root.</div>',
        unsafe_allow_html=True,
    )

tab_runs, tab_config, tab_launch = st.tabs(["Run Selector & Metrics", "Training Configuration", "Launch New Run"])

with tab_runs:
    if runs:
        names = [r.name for r in runs]
        chosen_name = st.selectbox("Training run", names, index=len(names) - 1)
        run = next(r for r in runs if r.name == chosen_name)

        status = "Completed" if (run.summary and run.summary.get("stop_reason")) else (
            "Logging in progress" if run.has_metrics else "No metrics yet")
        start_time = "—"
        if run.has_metrics:
            import datetime
            mtime = (run.path / "metrics.jsonl").stat().st_mtime
            start_time = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")

        metric_cards.metric_row([
            {"label": "Run Name", "value": run.name},
            {"label": "Epochs Logged", "value": str(run.n_epochs_logged)},
            {"label": "Last Updated", "value": start_time},
            {"label": "Status", "value": status},
        ])

        st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="fs-section-title">Training Metrics</div>', unsafe_allow_html=True)

        rows = metrics_service.load_metrics(run)
        if rows:
            epochs = [r["epoch"] for r in rows]
            st.plotly_chart(
                charts.loss_curve(epochs, [r.get("train_total") for r in rows], [r.get("val_total") for r in rows]),
                use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    charts.map_curve(epochs, [r.get("val_map50") for r in rows], [r.get("val_map50_95") for r in rows]),
                    use_container_width=True)
            with c2:
                if any(r.get("lr") is not None for r in rows):
                    st.plotly_chart(charts.lr_curve(epochs, [r.get("lr") for r in rows]), use_container_width=True)
                else:
                    st.markdown('<div class="fs-card">No learning-rate values were logged for this run.</div>',
                                unsafe_allow_html=True)
        else:
            st.markdown('<div class="fs-card">metrics.jsonl is empty or missing for this run.</div>',
                        unsafe_allow_html=True)

        st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
        colA, colB = st.columns(2)

        with colA:
            st.markdown('<div class="fs-section-title">Checkpoint Manager</div>', unsafe_allow_html=True)
            if run.checkpoints:
                for ckpt_name in run.checkpoints:
                    p = run.path / ckpt_name
                    tag = "Best" if ckpt_name == "best.pt" else ("Latest" if ckpt_name == "last.pt" else "")
                    st.markdown(
                        f"""
                        <div class="fs-card" style="margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
                          <div><b>{ckpt_name}</b> {metric_cards.badge(tag, "accent") if tag else ""}</div>
                          <div style="font-size:12px; color:#AAA6A0;">{metrics_service.checkpoint_size_mb(p)} MB</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<div class="fs-card">No checkpoint files (<code>best.pt</code> / <code>last.pt</code>) '
                    'were found for this run.</div>', unsafe_allow_html=True)

        with colB:
            st.markdown('<div class="fs-section-title">Training Configuration</div>', unsafe_allow_html=True)
            cfg = (run.summary or {}).get("config", {}) if run.summary else {}
            if cfg:
                show_keys = ["epochs", "batch_size", "base_channels", "patience", "lr",
                             "img_size", "val_fraction", "seed", "monitor"]
                for k in show_keys:
                    if k in cfg:
                        st.markdown(
                            f'<div class="fs-finding-row"><b>{k}</b>: {cfg[k]}</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="fs-card">No summary.json / config recorded for this run.</div>',
                            unsafe_allow_html=True)

        st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="fs-section-title">Experiment Comparison</div>', unsafe_allow_html=True)
        if len(runs) > 1:
            compare_names = st.multiselect("Compare runs", names, default=names[-min(2, len(names)):])
            fig_rows = []
            import plotly.graph_objects as go
            fig = go.Figure()
            for cname in compare_names:
                crun = next(r for r in runs if r.name == cname)
                crows = metrics_service.load_metrics(crun)
                if crows:
                    fig.add_trace(go.Scatter(
                        x=[r["epoch"] for r in crows], y=[r.get("val_total") for r in crows],
                        mode="lines", name=f"{cname} (val loss)"))
            fig.update_layout(paper_bgcolor="#28282D", plot_bgcolor="#28282D",
                               font=dict(color="#F4F1EB"), height=360,
                               xaxis=dict(gridcolor="#38383D"), yaxis=dict(gridcolor="#38383D"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('<div class="fs-card">Only one run is available — start another to compare.</div>',
                        unsafe_allow_html=True)

with tab_config:
    st.markdown(
        '<div class="fs-section-sub">Full recorded configuration for the most recent run (read-only).</div>',
        unsafe_allow_html=True)
    latest = metrics_service.latest_run()
    if latest and latest.summary:
        st.json(latest.summary.get("config", {}))
    else:
        st.markdown('<div class="fs-card">No run summary available yet.</div>', unsafe_allow_html=True)

with tab_launch:
    st.markdown(
        '<div class="fs-section-sub">Starts the real <code>train.py</code> script as a subprocess. '
        'This requires PyTorch to be installed and will block until the job finishes or is stopped — '
        'for long runs, prefer running it from a terminal.</div>', unsafe_allow_html=True)

    if paths.PROJECT_ROOT is None:
        st.markdown('<div class="fs-card">Backend project not found — cannot launch training.</div>',
                    unsafe_allow_html=True)
    else:
        with st.form("launch_training"):
            run_name = st.text_input("Run name", value="forgesight_run")
            c1, c2, c3, c4 = st.columns(4)
            epochs = c1.number_input("Epochs", min_value=1, max_value=500, value=40)
            batch_size = c2.number_input("Batch size", min_value=1, max_value=256, value=8)
            base_channels = c3.number_input("Base channels", min_value=4, max_value=256, value=16)
            patience = c4.number_input("Patience", min_value=1, max_value=100, value=10)
            submitted = st.form_submit_button("Start Training Run")

        if submitted:
            try:
                import torch  # noqa: F401
            except Exception:
                st.error("PyTorch is not installed in this environment, so train.py cannot run here. "
                         "Install requirements.txt in your local environment and retry.")
            else:
                cmd = [
                    sys.executable, "train.py",
                    "--coco", "data_synth/annotations.json",
                    "--images", "data_synth/images",
                    "--run-name", run_name,
                    "--epochs", str(epochs),
                    "--batch-size", str(batch_size),
                    "--base-channels", str(base_channels),
                    "--patience", str(patience),
                ]
                st.code(" ".join(cmd), language="bash")
                with st.spinner("Training... this can take a while on CPU."):
                    proc = subprocess.run(cmd, cwd=str(paths.PROJECT_ROOT),
                                           capture_output=True, text=True, timeout=3600)
                if proc.returncode == 0:
                    st.success(f"Run '{run_name}' finished. Reload this page to see its metrics.")
                else:
                    st.error("Training exited with an error:")
                    st.code(proc.stderr[-3000:] or proc.stdout[-3000:])
