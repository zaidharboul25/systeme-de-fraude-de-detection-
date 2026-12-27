"""Graphiques Plotly : axes discrets, une seule échelle, infobulles lisibles."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK, MUTED, GRID, SURFACE = "#1b2636", "#5a6778", "#e6ebf2", "#ffffff"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"


def layout(fig: go.Figure, height: int, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 12, "t": 8, "b": 8},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": "IBM Plex Sans, Segoe UI, sans-serif", "size": 13, "color": MUTED},
        hoverlabel={"bgcolor": "#14273f", "font": {"color": "#fff", "size": 13}, "bordercolor": "#14273f"},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None, "font": {"color": INK}},
        separators=",\u202f",
        dragmode=False,
        barcornerradius=4,
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, fixedrange=True)
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def hbar(labels: list[str], values: list[float], texts: list[str], hover: list[str], height: int | None = None) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=values[::-1], y=labels[::-1], orientation="h", marker_color=BLUE, width=0.6, text=texts[::-1],
            textposition="outside", textfont_color=INK, cliponaxis=False, customdata=hover[::-1],
            hovertemplate="%{customdata}<extra></extra>",
        )
    )  # fmt: skip
    layout(fig, height or 34 * len(labels) + 20)
    fig.update_xaxes(visible=False, range=[0, max([*values, 1e-9]) * 1.18])
    fig.update_yaxes(tickfont_color=INK, showgrid=False)
    return fig


def contributions(factors: list[dict]) -> go.Figure:
    """Contributions signées : rouge = augmente la probabilité, bleu = la diminue."""
    factors = factors[::-1]
    values = [f["contribution"] for f in factors]
    span = max(abs(v) for v in values) * 1.35
    fig = go.Figure(
        go.Bar(
            x=values, y=[f["facteur"] for f in factors], orientation="h", width=0.58,
            marker_color=[RED if v > 0 else BLUE for v in values],
            text=[f"{v:+.2f}".replace(".", ",") for v in values], textposition="outside", textfont_color=INK, cliponaxis=False,
            hovertemplate="%{y}<br>Contribution : %{text}<extra></extra>",
        )
    )  # fmt: skip
    layout(fig, 32 * len(factors) + 20)
    fig.update_xaxes(visible=False, range=[-span if min(values) < 0 else 0, span])
    fig.update_yaxes(tickfont_color=INK, showgrid=False)
    fig.add_vline(x=0, line_color="#98a2b3", line_width=1)
    return fig
