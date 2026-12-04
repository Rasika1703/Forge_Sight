from __future__ import annotations

import streamlit as st


def metric_card(label: str, value: str, delta: str | None = None, delta_dir: str = "flat") -> None:
    delta_html = f'<div class="fs-card-delta {delta_dir}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="fs-card">
          <div class="fs-card-label">{label}</div>
          <div class="fs-card-value">{value}</div>
          {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_row(cards: list[dict]) -> None:
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            metric_card(
                card.get("label", ""),
                card.get("value", "—"),
                card.get("delta"),
                card.get("delta_dir", "flat"),
            )


def badge(text: str, kind: str = "muted") -> str:
    return f'<span class="fs-badge {kind}">{text}</span>'
