"""
FinSage UI charts (Plotly). One axis per chart, thin marks, direct labels,
recessive grid, hover on every mark; colours from theme.py (validated).
"""

from __future__ import annotations

import plotly.graph_objects as go

from theme import (COMPANY_COLOR, COMPANY_NAME, DECREASE, GRID, HEAT_SCALE, HOVER_BG, HOVER_BORDER, INCREASE,
                   NEUTRAL, TEXT, TEXT_2, TOTAL)


def _layout(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=46 if title else 14, b=10),
        title=dict(text=title, x=0, font=dict(size=15, color=TEXT)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_2, size=12),
        hoverlabel=dict(bgcolor=HOVER_BG, bordercolor=HOVER_BORDER, font=dict(color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TEXT_2)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    return fig


def bn(value: float) -> str:
    return f"${value:,.1f}B" if abs(value) >= 1 else f"${value * 1000:,.0f}M"


def income_waterfall(steps: list, company: str, year: int, height: int = 380) -> go.Figure:
    """Revenue -> ... -> Net income; hover shows the filing cell (or the engine formula for derived steps)."""
    names = [s[0].replace(" ", "<br>", 1) if len(s[0]) > 12 else s[0] for s in steps]
    measures = [s[1] for s in steps]
    values = [s[2] for s in steps]
    hovers = []
    for _name, _m, _v, source in steps:
        source = source or {}
        if source.get("derived"):
            hovers.append(f"derived by the calculation engine<br>{source.get('row') or ''}")
        else:
            hovers.append(f"{source.get('row') or ''}<br>{source.get('filing')} · cell {source.get('cell')}"
                          f"<br>chunk {source.get('chunk')}")
    fig = go.Figure(go.Waterfall(
        x=names, y=values, measure=measures, text=[bn(abs(v)) if m != "relative" else ("−" if v < 0 else "+") + bn(abs(v))
                                                   for v, m in zip(values, measures)],
        textposition="outside", textfont=dict(color=TEXT, size=12), customdata=hovers,
        hovertemplate="<b>%{x}</b><br>%{text}<br>%{customdata}<extra></extra>",
        connector=dict(line=dict(color="rgba(100,116,139,0.45)", width=1, dash="dot")),
        increasing=dict(marker=dict(color=INCREASE)), decreasing=dict(marker=dict(color=DECREASE)),
        totals=dict(marker=dict(color=TOTAL)),
    ))
    fig.update_yaxes(tickprefix="$", ticksuffix="B")
    top = max(v for v in values if v is not None) * 1.15
    fig.update_yaxes(range=[0, top])
    return _layout(fig, height, f"{COMPANY_NAME.get(company, company)} · FY{year} income statement")


def growth_bridge(start_label: str, start: float, change: float, end_label: str, title: str) -> go.Figure:
    fig = go.Figure(go.Waterfall(
        x=[start_label, "Change", end_label], y=[start, change, None], measure=["absolute", "relative", "total"],
        text=[bn(start), ("+" if change >= 0 else "−") + bn(abs(change)), bn(start + change)],
        textposition="outside", textfont=dict(color=TEXT),
        connector=dict(line=dict(color="rgba(100,116,139,0.45)", width=1, dash="dot")),
        increasing=dict(marker=dict(color=INCREASE)), decreasing=dict(marker=dict(color=DECREASE)),
        totals=dict(marker=dict(color=TOTAL)), hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
    ))
    fig.update_yaxes(tickprefix="$", ticksuffix="B", range=[0, max(start, start + change) * 1.18])
    return _layout(fig, 320, title)


def company_bars(values: dict, title: str, suffix: str = "B", prefix: str = "$", height: int = 300) -> go.Figure:
    """Horizontal bars, one per company, company colour + direct value label."""
    companies = sorted(values, key=lambda c: values[c])
    fig = go.Figure(go.Bar(
        y=[COMPANY_NAME.get(c, c) for c in companies], x=[values[c] for c in companies], orientation="h",
        marker=dict(color=[COMPANY_COLOR.get(c, NEUTRAL) for c in companies], cornerradius=4),
        text=[f"{prefix}{values[c]:,.1f}{suffix}" if suffix == "B" else f"{values[c]:,.2f}{suffix}" for c in companies],
        textposition="outside", textfont=dict(color=TEXT), hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(values.values()) * 1.22], showticklabels=False)
    return _layout(fig, height, title)


def year_comparison(snapshot: dict, key: str, title: str) -> go.Figure:
    """Grouped bars per company: earlier FY faded, latest FY solid (the legend names both)."""
    fig = go.Figure()
    companies = [c for c in snapshot if isinstance(snapshot[c], dict)]
    years = sorted({y for c in companies for y in snapshot[c] if isinstance(y, int)})
    for i, year in enumerate(years):
        xs, ys, colors = [], [], []
        for c in companies:
            fact = snapshot[c].get(year, {}).get("facts", {}).get(key)
            if fact:
                xs.append(COMPANY_NAME.get(c, c))
                ys.append(fact["value_bn"])
                colors.append(COMPANY_COLOR.get(c, NEUTRAL))
        fig.add_bar(name=f"FY{year}", x=xs, y=ys, marker=dict(color=colors, opacity=1.0 if i == len(years) - 1 else 0.42,
                                                              cornerradius=4),
                    text=[bn(v) for v in ys], textposition="outside", textfont=dict(color=TEXT, size=11),
                    hovertemplate="%{x} FY" + str(year) + ": %{text}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06, showlegend=False)
    fig.update_yaxes(tickprefix="$", ticksuffix="B")
    return _layout(fig, 320, title)


def highlight_bars(labels: list[str], values: list[float], highlight: str, title: str, fmt: str = "{:.3f}",
                   height: int = 340) -> go.Figure:
    """Ranked horizontal bars; one highlighted bar (the system), the rest neutral."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    fig = go.Figure(go.Bar(
        y=[labels[i] for i in order], x=[values[i] for i in order], orientation="h",
        marker=dict(color=[TOTAL if labels[i] == highlight else NEUTRAL for i in order], cornerradius=4),
        text=[fmt.format(values[i]) for i in order], textposition="outside", textfont=dict(color=TEXT),
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(values) * 1.18], showticklabels=False)
    return _layout(fig, height, title)


def heatmap(rows: list[str], cols: list[str], z: list[list], title: str) -> go.Figure:
    """Sequential blue (one hue, light->dark) table of 0-1 scores with values printed."""
    fig = go.Figure(go.Heatmap(
        z=z, x=cols, y=rows, zmin=0, zmax=1, colorscale=HEAT_SCALE,
        text=[["n/a" if v is None else f"{100 * v:.0f}%" for v in row] for row in z],
        hovertemplate="%{y} · %{x}: %{text}<extra></extra>", showscale=False, xgap=2, ygap=2,
    ))
    # Value labels as annotations: white ink on dark (high) cells, dark ink on light cells (contrast).
    for i, row in enumerate(z):
        for j, v in enumerate(row):
            fig.add_annotation(x=cols[j], y=rows[i], showarrow=False, font=dict(size=12,
                               color="#ffffff" if (v is not None and v >= 0.62) else TEXT),
                               text="n/a" if v is None else f"{100 * v:.0f}%")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 60 + 46 * len(rows), title)
