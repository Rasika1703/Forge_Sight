from __future__ import annotations

import streamlit as st

from utils import data_loader


def render_grid(images: list[dict], ncols: int = 4, key_prefix: str = "gal") -> str | None:
    """Renders a thumbnail grid. Returns the file_name of a clicked image, if any."""
    selected = None
    rows = [images[i:i + ncols] for i in range(0, len(images), ncols)]
    for r, row in enumerate(rows):
        cols = st.columns(ncols)
        for c, im in enumerate(row):
            with cols[c]:
                path = data_loader.image_file_path(im["file_name"])
                if path:
                    st.image(str(path), use_column_width=True)
                anns = data_loader.annotations_for_image(im["id"])
                st.caption(f"{im['file_name']}  ·  {im['width']}×{im['height']}  ·  {len(anns)} ann.")
                if st.button("Inspect", key=f"{key_prefix}_{im['id']}", use_container_width=True):
                    selected = im["file_name"]
    return selected
