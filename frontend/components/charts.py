from __future__ import annotations

import plotly.graph_objects as go

BG = "#28282D"
GRID = "#38383D"
TEXT = "#F4F1EB"
MUTED = "#AAA6A0"
PALETTE = ["#D68B62", "#A99BC8", "#76A88A", "#D7A45A", "#D9B5A7", "#C96A5E"]


def _base_layout(title: str | None = None, height: int = 360) -> dict:
    layout = dict(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT, size=12.5),
        margin=dict(l=40, r=20, t=40 if title else 20, b=40),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.2),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
    )
    if title:
        layout["title"] = title
    return layout


def loss_curve(epochs: list[int], train_loss: list[float], val_loss: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_loss, mode="lines", name="Train loss",
                              line=dict(color=PALETTE[0], width=2.2)))
    fig.add_trace(go.Scatter(x=epochs, y=val_loss, mode="lines", name="Validation loss",
                              line=dict(color=PALETTE[1], width=2.2)))
    fig.update_layout(**_base_layout())
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Loss")
    return fig


def map_curve(epochs: list[int], map50: list[float], map5095: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=map50, mode="lines", name="mAP@0.5",
                              line=dict(color=PALETTE[2], width=2.2)))
    fig.add_trace(go.Scatter(x=epochs, y=map5095, mode="lines", name="mAP@[.5:.95]",
                              line=dict(color=PALETTE[3], width=2.2)))
    fig.update_layout(**_base_layout())
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="mAP")
    return fig


def class_donut(labels: list[str], values: list[int]) -> go.Figure:
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=0.58,
        marker=dict(colors=PALETTE, line=dict(color=BG, width=2)),
        textfont=dict(color=TEXT),
    )])
    fig.update_layout(**_base_layout(height=320))
    fig.update_layout(showlegend=True)
    return fig


def class_bar(labels: list[str], values: list[int], title: str | None = None) -> go.Figure:
    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=PALETTE[: len(labels)])])
    fig.update_layout(**_base_layout(title=title))
    return fig


def lr_curve(epochs: list[int], lr: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=lr, mode="lines", name="Learning rate",
                              line=dict(color=PALETTE[4], width=2)))
    fig.update_layout(**_base_layout())
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="LR")
    return fig
