"""Plotly charts and the shared colour system."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src import analysis as an
from src.analysis import BY_KEY, NORMAL, REPLAY_FLOOD, REPLAY_QUIET, Indicator

BG, PANEL, LINE = "#0B1728", "#12233A", "#24384F"
TEXT, MUTED, ACCENT = "#E6EDF5", "#A3B4C6", "#2BB3B8"
# One fixed colour per scenario. Checked for colour-blind separation and contrast on PANEL.
COLORS = {NORMAL: "#2FAA86", "De-auth DoS": "#D0403F", "Replay": "#C9901C",
          "Evil Twin": "#7A68D8", "False Data Injection": "#D070B0",
          REPLAY_FLOOD: "#C9901C", REPLAY_QUIET: "#C9901C"}
SCALE = [[0, "#172C46"], [1, "#1F858C"]]   # one hue, dark to light: more colour = higher value
FONT = "Source Sans, Source Sans Pro, Segoe UI, sans-serif"
HEIGHT = 290
LEGEND_HEIGHT = 41   # added to a chart without a legend so that it lines up with a neighbour that has one


def style(fig: go.Figure, height: int = HEIGHT) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=14), margin=dict(l=4, r=12, t=8, b=4), showlegend=False,
        hoverlabel=dict(bgcolor=BG, bordercolor=LINE, font=dict(family=FONT, color=TEXT, size=14)),
        barcornerradius=4, bargap=.32, bargroupgap=.08, dragmode=False)
    axis = dict(gridcolor=LINE, zeroline=False, automargin=True, tickfont=dict(color=MUTED, size=13),
                title_font=dict(color=MUTED, size=13), title_standoff=8)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis, ticksuffix="  ")
    fig.update_traces(textfont=dict(color=TEXT, size=14), constraintext="none", selector=dict(type="bar"))
    return fig


def names_on_y(fig: go.Figure) -> go.Figure:
    return fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=TEXT, size=14))


def label_pct(v: float) -> str:
    return "0%" if v == 0 else "<1%" if v < 1 else ">99%" if 99.5 <= v < 100 else f"{v:.0f}%"


# --------------------------------------------------------------------------- page 1
def donut(kpis: dict) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=["Normal", "Attack"], values=[kpis["normal"], kpis["attack"]], hole=.7, sort=False,
        direction="clockwise", marker=dict(colors=[COLORS[NORMAL], COLORS["De-auth DoS"]], line=dict(color=PANEL, width=3)),
        texttemplate="%{label}<br>%{percent:.0%}", textposition="outside", textfont=dict(size=16, color=TEXT),
        hovertemplate="%{label}: %{value:,} packets (%{percent:.1%})<extra></extra>"))
    fig.add_annotation(text=f"<b>{kpis['total']:,}</b><br>packets", showarrow=False, font=dict(size=19, color=TEXT))
    style(fig)
    return fig.update_layout(margin=dict(l=16, r=16, t=40, b=40))


def scenario_bars(c: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(
        y=c.scenario, x=c.packets, orientation="h", width=.5, marker_color=[COLORS[s] for s in c.scenario],
        text=[f"{p:,}" for p in c.packets], textposition="outside", cliponaxis=False,
        customdata=c[["percent", "recordings"]],
        hovertemplate="%{y}<br>%{x:,} packets (%{customdata[0]:.1f}%)<br>from %{customdata[1]} recordings<extra></extra>"))
    names_on_y(style(fig))
    return fig.update_xaxes(title_text="Number of packets", range=[0, c.packets.max() * 1.13], tickformat=",")


# --------------------------------------------------------------------------- page 2
def normal_vs(table: pd.DataFrame, scenario: str) -> go.Figure:
    """Side-by-side bars: share of normal packets and share of attack packets in each category."""
    table = table[table.groupby("level")["percent"].transform("max") > 0]
    fig = go.Figure()
    for g in (NORMAL, scenario):
        d = table[table.group.eq(g)]
        fig.add_bar(y=d.level.astype(str).str.replace(" (", "\u00a0\u00a0<br>(", regex=False), x=d.percent, name=g, orientation="h",
                    marker_color=COLORS[g], text=[label_pct(v) for v in d.percent], textposition="outside", cliponaxis=False,
                    customdata=d.level.astype(str),
                    hovertemplate=f"{g}<br>%{{customdata}}: %{{x:.2f}}% of packets<extra></extra>")
    names_on_y(style(fig))
    return fig.update_xaxes(title_text="Share of packets (%)", range=[0, 112], tickvals=[0, 25, 50, 75, 100])


def gap_boxes(s: pd.DataFrame) -> go.Figure:
    """Box plot from pre-computed percentiles, so every packet counts but few numbers reach the browser."""
    fig = go.Figure()
    for r in s.itertuples():
        fig.add_trace(go.Box(
            y=[r.scenario], q1=[r.q1], median=[r.median], q3=[r.q3], lowerfence=[r.p5], upperfence=[r.p95],
            orientation="h", name=r.scenario, width=.45, line=dict(color=COLORS[r.scenario], width=2), hoverinfo="skip"))
        # One wide invisible target gives a single clean tooltip instead of five overlapping ones.
        fig.add_trace(go.Scatter(
            x=[r.median], y=[r.scenario], mode="markers", marker=dict(size=34, opacity=0),
            customdata=[[r.q1, r.q3, r.p5, r.p95]],
            hovertemplate="%{y}<br>Typical gap: %{x:.1f} ms<br>Middle half: %{customdata[0]:.1f} to %{customdata[1]:.1f} ms"
                          "<br>5th to 95th percentile: %{customdata[2]:.2f} to %{customdata[3]:,.0f} ms<extra></extra>"))
    names_on_y(style(fig, HEIGHT + LEGEND_HEIGHT))
    fig.update_yaxes(tickmode="array", tickvals=list(s.scenario),
                     ticktext=[f"{r.scenario}<br><b>{r.median:.1f} ms</b>" for r in s.itertuples()])
    return fig.update_xaxes(type="log", title_text="Milliseconds (log scale)",
                            tickvals=[.01, .1, 1, 10, 100, 1000, 10000],
                            ticktext=["0.01", "0.1", "1", "10", "100", "1,000", "10,000"])


def _grid(z, x, y, text, hover, height: int) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, zmin=0, zmax=100, colorscale=SCALE, showscale=False, xgap=3, ygap=3, text=text,
        texttemplate="%{text}", textfont=dict(size=15, color="#FFFFFF"), customdata=hover,
        hovertemplate="%{customdata}<extra></extra>", hoverongaps=False))
    names_on_y(style(fig, height))
    return fig.update_xaxes(side="top", showgrid=False, tickfont=dict(color=TEXT, size=14), tickangle=0)


def mix_grid(table: pd.DataFrame, ind: Indicator) -> go.Figure:
    """One indicator across all scenarios: each row adds up to 100%."""
    groups = list(dict.fromkeys(table.group))
    p = table.assign(level=table.level.astype(str)).pivot(index="group", columns="level", values="percent")
    p = p.loc[groups, [c for c in ind.levels if p[c].max() > 0]]
    hover = [[f"{g}<br>{c}: {p.loc[g, c]:.2f}% of packets" for c in p.columns] for g in p.index]
    wrap = {c: c.replace(" (", "<br>(") if "(" in c else c.replace(" ", "<br>", 1) if len(c) > 14 else c for c in p.columns}
    return _grid(p.to_numpy(), list(wrap.values()), [g + (" *" if g in an.CONTEXT else "") for g in p.index],
                 [[label_pct(v) for v in r] for r in p.to_numpy()], hover, 50 + 42 * len(p))


# --------------------------------------------------------------------------- page 3
_COLUMN = {"De-auth DoS": "De-auth<br>DoS", REPLAY_FLOOD: "Replay<br>with Flood", REPLAY_QUIET: "Quiet<br>Replay",
           "Evil Twin": "Evil<br>Twin *", "False Data Injection": "False Data<br>Injection *"}


def score_grid(m: pd.DataFrame, height: int) -> go.Figure:
    columns, names = [_COLUMN.get(g, g) for g in m.columns], [BY_KEY[k].label for k in m.index]
    text = [["" if pd.isna(v) else f"{v:.0f}%" for v in r] for r in m.to_numpy()]
    hover = [[f"{BY_KEY[k].label}, {g}<br>{m.loc[k, g]:.1f}% different from normal" for g in m.columns] for k in m.index]
    fig = _grid(m.to_numpy(), columns, names, text, hover, height)
    for k, name in zip(m.index, names):
        for g, column in zip(m.columns, columns):
            if pd.isna(m.loc[k, g]):
                fig.add_annotation(x=column, y=name, text="n/a", showarrow=False, font=dict(color=MUTED, size=14))
    return fig


def ranking(rank: pd.DataFrame, by: str, height: int) -> go.Figure:
    d = rank.sort_values(by, ascending=False)
    fig = go.Figure(go.Bar(
        y=d.label, x=d[by], orientation="h", width=.5, marker_color=ACCENT, name="Attack vs normal",
        text=[f"{v:.0f}%" for v in d[by]], textposition="outside", cliponaxis=False, customdata=d[["stands_out", "recordings"]],
        hovertemplate="%{y}<br>%{x:.1f}% different from normal traffic"
                      "<br>stood out in %{customdata[0]} of %{customdata[1]} recordings<extra></extra>"))
    fig.add_trace(go.Scatter(
        y=d.label, x=d.normal_limit, mode="markers", name="Normal variation",
        marker=dict(symbol="line-ns", size=22, line=dict(width=3, color=TEXT)),
        hovertemplate="%{y}<br>Normal recordings differ by up to %{x:.1f}%<extra></extra>"))
    names_on_y(style(fig, height))
    return fig.update_xaxes(title_text="Difference from normal (%)", range=[0, 100])


# --------------------------------------------------------------------------- page 4
def disconnect_bars(d: pd.DataFrame) -> go.Figure:
    """One bar per kind of traffic: its share of disconnect commands."""
    fig = go.Figure(go.Bar(
        y=[f"<b>{r.group}</b>\u00a0\u00a0<br>{r.recordings} recordings" for r in d.itertuples()], x=d.percent, orientation="h", width=.56,
        marker_color=[COLORS[g] for g in d.group], text=[f"<b>{label_pct(v)}</b>" for v in d.percent], textposition="outside",
        cliponaxis=False, customdata=d[["group", "low", "high"]],
        hovertemplate="%{customdata[0]}<br>%{x:.2f}% of packets are disconnect commands"
                      "<br>Single recordings: %{customdata[1]:.1f}% to %{customdata[2]:.1f}%<extra></extra>"))
    names_on_y(style(fig, 330))
    fig.update_traces(textfont=dict(size=20))
    return fig.update_xaxes(title_text="Disconnect commands (% of packets)", range=[0, 100], tickvals=[0, 25, 50, 75, 100])
