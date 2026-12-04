from __future__ import annotations

import streamlit as st

from utils import common, data_loader
from components import metric_cards, charts, image_gallery, detection_viewer
from utils import paths

common.bootstrap(
    active="Dataset Explorer",
    title="Dataset Explorer",
    subtitle="Explore, inspect and analyse your computer vision dataset.",
)


def cv2_to_rgb(img):
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

summary = data_loader.get_dataset_summary()

if summary is None:
    st.markdown(
        '<div class="fs-card">No dataset was found. Expected a COCO file at '
        '<code>data_synth/annotations.json</code> with images under <code>data_synth/images/</code>. '
        'Run <code>python scripts/make_synthetic_dataset.py --out data_synth --n 150</code> '
        '(or point <code>FORGESIGHT_PROJECT_ROOT</code> at your real dataset) and reload.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# ---------------------------------------------------------------- summary
st.markdown('<div class="fs-section-title">Dataset Summary</div>', unsafe_allow_html=True)
metric_cards.metric_row([
    {"label": "Total Images", "value": f"{summary.n_images:,}"},
    {"label": "Total Annotations", "value": f"{summary.n_annotations:,}"},
    {"label": "Classes", "value": f"{summary.n_categories}", "delta": ", ".join(summary.categories)},
    {"label": "Format", "value": "COCO", "delta": f"{summary.images_without_annotations} unannotated images"},
])

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

tab_gallery, tab_classes, tab_inspect = st.tabs(["Image Gallery", "Class Analysis", "Annotation Inspector"])

# ---------------------------------------------------------------- image gallery
with tab_gallery:
    st.markdown(
        '<div class="fs-section-sub">Grid of real dataset images. Click "Inspect" on any thumbnail to '
        'jump to the Annotation Inspector tab.</div>', unsafe_allow_html=True)
    images = data_loader.list_images()
    page_size = 12
    n_pages = max(1, (len(images) + page_size - 1) // page_size)
    page_idx = st.number_input("Page", min_value=1, max_value=n_pages, value=1, step=1) - 1
    page_images = images[page_idx * page_size: page_idx * page_size + page_size]
    clicked = image_gallery.render_grid(page_images, ncols=4, key_prefix="gallery")
    if clicked:
        st.session_state["inspect_file"] = clicked
        st.info(f"Selected {clicked} — open the Annotation Inspector tab to view it.")

# ---------------------------------------------------------------- class analysis
with tab_classes:
    dist = data_loader.class_distribution()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="fs-section-title">Class Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.class_donut(list(dist.keys()), list(dist.values())), use_container_width=True)
    with col2:
        st.markdown('<div class="fs-section-title">Object Count by Class</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.class_bar(list(dist.keys()), list(dist.values())), use_container_width=True)

    st.markdown('<div class="fs-section-title">Dataset Imbalance Analysis</div>', unsafe_allow_html=True)
    try:
        import audit_tools as at
        ctx = at.AuditContext(coco_path=paths.coco_path())
        imbalance = at.analyze_class_imbalance(ctx)
        c1, c2, c3 = st.columns(3)
        c1.metric("Imbalance ratio (max/min)", imbalance.get("imbalance_ratio_max_over_min"))
        c2.metric("Normalized entropy", imbalance.get("normalized_entropy"))
        c3.metric("Severity", imbalance.get("severity"))
    except Exception as e:
        st.markdown(f'<div class="fs-card">Could not compute imbalance (audit_tools unavailable: {e}).</div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- annotation inspector
with tab_inspect:
    images = data_loader.list_images()
    file_names = [im["file_name"] for im in images]
    default_idx = 0
    if st.session_state.get("inspect_file") in file_names:
        default_idx = file_names.index(st.session_state["inspect_file"])
    chosen = st.selectbox("Select an image", file_names, index=default_idx if file_names else 0)

    if chosen:
        img_meta = next(im for im in images if im["file_name"] == chosen)
        anns = data_loader.annotations_for_image(img_meta["id"])
        cats = data_loader.category_lookup()

        col_a, col_b = st.columns([2, 1])
        with col_a:
            path = data_loader.image_file_path(chosen)
            if path:
                import cv2
                img = cv2.imread(str(path))
                boxes = [detection_viewer.xywh_to_xyxy(a["bbox"]) for a in anns]
                labels = [cats.get(a["category_id"], "?") for a in anns]
                annotated = detection_viewer.draw_annotations(img, boxes, labels)
                sub_a, sub_b = st.tabs(["Annotated", "Original"])
                with sub_a:
                    st.image(cv2_to_rgb(annotated), use_column_width=True)
                with sub_b:
                    st.image(cv2_to_rgb(img), use_column_width=True)
            else:
                st.warning("Image file not found on disk.")

        with col_b:
            st.markdown(f'<div class="fs-section-title">{chosen}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="fs-section-sub">{img_meta["width"]}×{img_meta["height"]} px &middot; '
                f'{len(anns)} annotation(s)</div>', unsafe_allow_html=True)
            for a in anns:
                cname = cats.get(a["category_id"], "?")
                x, y, w, h = a["bbox"]
                st.markdown(
                    f"""
                    <div class="fs-card" style="margin-bottom:8px;">
                      <b>{cname}</b><br/>
                      <span style="font-size:11.5px; color:#AAA6A0;">
                      bbox: [{x:.1f}, {y:.1f}, {w:.1f}, {h:.1f}] &middot; area: {a.get('area', w*h):.0f} px²
                      </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
