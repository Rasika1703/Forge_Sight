from __future__ import annotations

import json

import streamlit as st

from utils import common, audit_service
from components import metric_cards

common.bootstrap(
    active="AI Audit",
    title="AI Intelligence & Audit",
    subtitle="Analyse dataset quality, training performance and model reliability.",
)

avail = audit_service.check_availability()

if not avail.audit_tools_importable or not avail.coco_available:
    st.markdown(
        f'<div class="fs-card">Audit tools are unavailable: '
        f'{avail.reason or "no dataset found at data_synth/annotations.json."}</div>',
        unsafe_allow_html=True,
    )
    st.stop()

report = st.session_state.get("audit_report")
if report is None or st.button("Run Audit", use_container_width=False):
    with st.spinner("Running dataset, training and integrity audits..."):
        report = audit_service.run_full_audit()
    st.session_state["audit_report"] = report

if report is None:
    st.markdown('<div class="fs-card">Audit could not be run.</div>', unsafe_allow_html=True)
    st.stop()

findings = audit_service.derive_findings(report)

# ---------------------------------------------------------------- audit overview
ds = report.get("dataset_overview", {})
tm = report.get("training_metrics")
sev_counts = {"High": 0, "Medium": 0, "Low": 0, "Info": 0}
for f in findings:
    sev_counts[f["severity"]] = sev_counts.get(f["severity"], 0) + 1

metric_cards.metric_row([
    {"label": "Dataset Quality", "value": "Valid" if ds.get("schema_valid") else "Issues found",
     "delta_dir": "up" if ds.get("schema_valid") else "down"},
    {"label": "Training Health", "value": "Logged" if tm else "No run",
     "delta_dir": "up" if tm else "flat"},
    {"label": "Model Evaluation", "value": f"{sev_counts['High']} high-severity finding(s)",
     "delta_dir": "down" if sev_counts["High"] else "up"},
    {"label": "Data Consistency",
     "value": "No integrity issues" if sum(
         (report.get("integrity") or {}).get(k, 0) for k in
         ("n_out_of_bounds", "n_extreme_aspect_ratio_gt20", "n_duplicate_boxes", "n_images_without_annotations")
     ) == 0 else "Check findings",
     "delta_dir": "up"},
])

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

tab_findings, tab_assistant, tab_report = st.tabs(["Findings", "AI Assistant", "Audit Reports"])

with tab_findings:
    categories = sorted(set(f["category"] for f in findings))
    chosen_cat = st.multiselect("Filter by category", categories, default=categories)
    sev_color = {"High": "danger", "Medium": "warning", "Low": "success", "Info": "muted"}
    for f in findings:
        if f["category"] not in chosen_cat:
            continue
        st.markdown(
            f"""
            <div class="fs-finding">
              <div class="fs-finding-title">{f['title']}
                {metric_cards.badge(f['severity'], sev_color.get(f['severity'], 'muted'))}
                {metric_cards.badge(f['category'], 'muted')}
              </div>
              <div class="fs-finding-row"><b>Evidence:</b> {f['evidence']}</div>
              <div class="fs-finding-row"><b>Explanation:</b> {f['explanation']}</div>
              <div class="fs-finding-row"><b>Recommendation:</b> {f['recommendation']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if not any(f["category"] in chosen_cat for f in findings):
        st.markdown('<div class="fs-card">No findings in the selected categories.</div>', unsafe_allow_html=True)

with tab_assistant:
    st.markdown(
        '<div class="fs-section-sub">Ask questions about the dataset, training history, or audit '
        'findings. Answers are grounded in the real tool outputs above; the LLM layer requires an '
        'Anthropic API key (set on the Settings page).</div>', unsafe_allow_html=True)
    question = st.text_input("Ask a question", placeholder="e.g. Are there suspiciously small boxes?")
    if st.button("Ask"):
        with st.spinner("Thinking..."):
            answer = audit_service.ask_assistant(question, report)
        if answer["ok"]:
            st.success(answer["message"])
        else:
            st.info(answer["message"])

    st.markdown('<div class="fs-section-title" style="margin-top:14px;">Deterministic tool outputs</div>',
                unsafe_allow_html=True)
    st.caption("These are the real, calculated results the AI Assistant draws on — nothing here is model-generated.")
    with st.expander("parse_coco_annotations"):
        st.json(report.get("dataset_overview", {}))
    with st.expander("analyze_class_imbalance"):
        st.json(report.get("class_imbalance", {}))
    with st.expander("find_small_boxes"):
        st.json(report.get("small_boxes", {}))
    with st.expander("check_annotation_integrity"):
        st.json(report.get("integrity", {}))
    with st.expander("analyze_training_metrics"):
        st.json(report.get("training_metrics") or {"status": "no run available"})

with tab_report:
    st.markdown(
        '<div class="fs-section-sub">Download the full audit (findings + raw tool outputs) as JSON.</div>',
        unsafe_allow_html=True)
    export = {"findings": findings, "raw_tool_outputs": report}
    st.download_button(
        "Download Audit Report (JSON)",
        data=json.dumps(export, indent=2, default=str),
        file_name="forgesight_audit_report.json",
        mime="application/json",
        use_container_width=True,
    )
    st.json(export)
