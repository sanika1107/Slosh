"""Look and feel for the SLOSH monitor: page styles, small HTML pieces and Altair chart helpers.

Kept apart from app.py so the page logic reads top to bottom. Everything here is presentation;
nothing reads run files.
"""
from __future__ import annotations

import html
import math
import re
from typing import Iterable, Sequence

import altair as alt
import pandas as pd
import streamlit as st

# ---- palette (categorical slots in fixed order; status colours reserved for on time / late)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
INK, INK_2, GRID, AXIS = "#1d1d1b", "#66645e", "#e6e3dc", "#c4c0b6"
FONT = "IBM Plex Sans, system-ui, -apple-system, Segoe UI, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, h1, h2, h3, h4 { font-family: %(font)s; }
.stApp { background: #f7f6f2; }
header[data-testid="stHeader"] { background: rgba(247,246,242,0.92); backdrop-filter: blur(6px); border-bottom: 1px solid #e2dfd6; }
div.block-container { padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: #efede6; border-right: 1px solid #e2dfd6; }
section[data-testid="stSidebar"] div.block-container { padding-top: 1rem; }
h1, h2, h3 { letter-spacing: -0.01em; color: %(ink)s; }
code { font-family: %(mono)s; font-size: 0.85em; background: #ecebe5; color: #3b3a36; padding: 0.05em 0.35em; border-radius: 4px; }

/* tabs: plain underline, no pill */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #e2dfd6; }
.stTabs [data-baseweb="tab"] { padding: 0.5rem 0; height: auto; background: transparent; }
.stTabs [data-baseweb="tab"] p { font-size: 0.95rem; font-weight: 500; color: %(ink2)s; }
.stTabs [aria-selected="true"] p { color: %(ink)s; }

/* header */
.sl-brand { font-family: %(mono)s; font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; color: %(ink2)s; }
.sl-brand b { color: %(ink)s; }
.sl-title { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; margin: 0.15rem 0 0.2rem; }
.sl-title h2 { margin: 0; padding: 0; font-size: 1.4rem; font-weight: 600; font-family: %(mono)s; line-height: 1.3; word-break: break-all; }
.sl-sub { color: %(ink2)s; font-size: 0.92rem; margin-bottom: 0.2rem; }
.sl-facts { display: flex; flex-wrap: wrap; gap: 0.5rem 1.6rem; margin: 0.9rem 0 1.1rem; font-size: 0.95rem; color: %(ink)s; }
.sl-fact { display: inline-flex; align-items: center; gap: 0.45rem; white-space: nowrap; }
.sl-fact b { font-weight: 600; }
.sl-fact .sl-dot { flex: none; }
.sl-callout { background: #fff; border: 1px solid #e4e1d8; border-left: 3px solid #1b64be; border-radius: 8px;
              padding: 0.8rem 1rem; margin: 0.2rem 0 1rem; font-size: 0.93rem; color: %(ink)s; line-height: 1.55; }
.sl-callout b { font-weight: 600; }

/* status chip: dot + label, never colour alone */
.sl-chip { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.78rem; font-weight: 500;
           padding: 0.18rem 0.6rem; border-radius: 999px; border: 1px solid #dcd8ce; background: #fff; color: %(ink)s; }
.sl-dot { width: 8px; height: 8px; border-radius: 50%%; display: inline-block; }
.sl-dot.pulse { animation: slpulse 1.6s ease-in-out infinite; }
@keyframes slpulse { 0%%, 100%% { opacity: 1; } 50%% { opacity: 0.35; } }

/* stat cards */
.sl-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; margin: 0.2rem 0 1.2rem; }
.sl-card { background: #fff; border: 1px solid #e4e1d8; border-radius: 10px; padding: 0.85rem 1rem 0.75rem; position: relative; }
.sl-card .k { font-size: 0.78rem; color: %(ink2)s; display: flex; justify-content: space-between; gap: 0.5rem; }
.sl-card .k span.q { cursor: help; color: #a39f94; }
.sl-card .v { font-size: 1.7rem; font-weight: 600; color: %(ink)s; margin-top: 0.15rem; line-height: 1.15; }
.sl-card .v small { font-size: 0.95rem; font-weight: 500; color: %(ink2)s; margin-left: 0.15rem; }
.sl-card .f { font-size: 0.78rem; color: %(ink2)s; margin-top: 0.3rem; display: flex; align-items: center; gap: 0.35rem; }
.sl-card svg { display: block; margin-top: 0.35rem; }

/* section labels */
.sl-h { font-size: 0.98rem; font-weight: 600; color: %(ink)s; margin: 0.4rem 0 0; }
.sl-hint { font-size: 0.82rem; color: %(ink2)s; margin: 0.1rem 0 0.3rem; }

/* empty / waiting states */
.sl-empty { border: 1px dashed #cfcabd; border-radius: 10px; padding: 1.1rem 1.2rem; color: %(ink2)s; background: #fbfaf7; font-size: 0.92rem; }
.sl-empty b { color: %(ink)s; }

/* compare table */
table.sl-cmp { width: 100%%; border-collapse: collapse; font-size: 0.9rem; background: #fff; border: 1px solid #e4e1d8; border-radius: 10px; overflow: hidden; }
table.sl-cmp th, table.sl-cmp td { padding: 0.55rem 0.8rem; border-bottom: 1px solid #efece5; text-align: right; }
table.sl-cmp th:first-child, table.sl-cmp td:first-child { text-align: left; }
table.sl-cmp th { font-weight: 500; color: %(ink2)s; font-size: 0.8rem; background: #faf9f6; }
table.sl-cmp td.num { font-family: %(mono)s; font-variant-numeric: tabular-nums; }
table.sl-cmp tr:last-child td { border-bottom: none; }
table.sl-cmp td.win { font-weight: 600; }
table.sl-cmp .note { display: block; font-size: 0.74rem; color: %(ink2)s; font-weight: 400; }

/* provenance list */
dl.sl-dl { display: grid; grid-template-columns: max-content 1fr; gap: 0.35rem 1.2rem; font-size: 0.9rem; margin: 0.3rem 0 1rem; }
dl.sl-dl dt { color: %(ink2)s; }
dl.sl-dl dd { margin: 0; color: %(ink)s; }

/* sidebar run card */
.sl-run { background: #fff; border: 1px solid #e2dfd6; border-radius: 8px; padding: 0.6rem 0.75rem; font-size: 0.82rem; color: %(ink2)s; line-height: 1.6; }
.sl-run b { color: %(ink)s; font-weight: 500; }
</style>
""" % {"font": FONT, "mono": MONO, "ink": INK, "ink2": INK_2}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


# ---- small HTML pieces -------------------------------------------------------------------------
def chip(label: str, color: str, pulse: bool = False) -> str:
    cls = "sl-dot pulse" if pulse else "sl-dot"
    return f'<span class="sl-chip"><span class="{cls}" style="background:{color}"></span>{esc(label)}</span>'


def sparkline(values: Sequence[float], color: str = SERIES[0], width: int = 160, height: int = 28) -> str:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(vals) < 2:
        return ""
    vals = vals[-90:]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    step = width / (len(vals) - 1)
    pts = " ".join(f"{i * step:.1f},{height - 2 - (v - lo) / span * (height - 4):.1f}" for i, v in enumerate(vals))
    last_x, last_y = pts.split(" ")[-1].split(",")
    return (f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<polyline fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round" '
            f'vector-effect="non-scaling-stroke" points="{pts}"/>'
            f'<circle cx="{last_x}" cy="{last_y}" r="2.4" fill="{color}"/></svg>')


def card(label: str, value: str, foot: str = "", help: str = "", unit: str = "", spark: str = "",
         dot: str | None = None) -> str:
    q = f'<span class="q" title="{esc(help)}">?</span>' if help else ""
    d = f'<span class="sl-dot" style="background:{dot}"></span>' if dot else ""
    u = f"<small>{esc(unit)}</small>" if unit else ""
    f = f'<div class="f">{d}{foot}</div>' if foot else ""
    return f'<div class="sl-card"><div class="k">{esc(label)}{q}</div><div class="v">{esc(value)}{u}</div>{f}{spark}</div>'


def cards(items: Iterable[str]) -> None:
    st.markdown('<div class="sl-cards">' + "".join(items) + "</div>", unsafe_allow_html=True)


def section(title: str, hint: str = "", where=st) -> None:
    where.markdown(f'<div class="sl-h">{esc(title)}</div>' + (f'<div class="sl-hint">{hint}</div>' if hint else ""),
                   unsafe_allow_html=True)


def empty(text: str, where=st) -> None:
    where.markdown(f'<div class="sl-empty">{text}</div>', unsafe_allow_html=True)


def ago(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 60:
        return f"{s} s ago"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h ago"
    return f"{s // 86400} d ago"


# ---- Altair --------------------------------------------------------------------------------------
def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height, background="transparent")
            .configure(font=FONT)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=INK_2, titleColor=INK_2, labelFontSize=11, titleFontSize=11,
                            titleFontWeight=400, gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                            labelPadding=4)
            .configure_legend(orient="top", direction="horizontal", title=None, labelColor=INK,
                              labelFontSize=12, symbolType="stroke", symbolStrokeWidth=3, symbolSize=200,
                              columnPadding=16, padding=0, offset=6))


def lines(df: pd.DataFrame, x: str, x_title: str, y_title: str, series: Sequence[str],
          colors: Sequence[str] | None = None, height: int = 230, rule: float | None = None,
          rule_label: str = "", y_format: str = ",.2f", y_domain: tuple | None = None) -> alt.Chart:
    """Multi-series line chart with a hover crosshair and one tooltip listing every series."""
    cols = [c for c in series if c in df.columns]
    long = df[[x] + cols].melt(x, var_name="series", value_name="value").dropna()
    colors = list(colors or SERIES[: len(cols)])
    color = alt.Color("series:N", scale=alt.Scale(domain=cols, range=colors[: len(cols)]),
                      legend=alt.Legend() if len(cols) > 1 else None)
    y_scale = alt.Scale(domain=list(y_domain)) if y_domain else alt.Scale(zero=True, nice=True)
    base = alt.Chart(long).encode(x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(grid=False, tickCount=8)))
    line = base.mark_line(strokeWidth=2, interpolate="monotone").encode(
        y=alt.Y("value:Q", title=y_title, scale=y_scale, axis=alt.Axis(tickCount=5, format=y_format.lstrip(","))),
        color=color)
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", clear="pointerout", empty=False)
    wide = df[[x] + cols].dropna(how="all", subset=cols)
    tips = [alt.Tooltip(f"{x}:Q", title=x_title, format=",.0f")] + \
           [alt.Tooltip(field=_field(c), type="quantitative", title=c, format=y_format) for c in cols]
    catcher = alt.Chart(wide).mark_rule(strokeWidth=12, opacity=0).encode(x=f"{x}:Q", tooltip=tips).add_params(hover)
    cross = alt.Chart(wide).mark_rule(color=AXIS, strokeWidth=1).encode(x=f"{x}:Q").transform_filter(hover)
    dots = line.mark_point(filled=True, size=50, stroke="white", strokeWidth=1.5, opacity=1).transform_filter(hover)
    layers = [line, cross, dots, catcher]
    if rule is not None:
        layers.insert(0, _rule(rule, rule_label))
    return _style(alt.layer(*layers), height)


def _field(name: str) -> str:
    """Escape a column name for Vega-Lite, which reads dots and brackets as nested access."""
    return re.sub(r"([.\[\]\\])", r"\\\1", name)


def _rule(y: float, label: str) -> alt.LayerChart:
    d = pd.DataFrame({"y": [y], "label": [label]})
    r = alt.Chart(d).mark_rule(color=INK_2, strokeDash=[4, 3], strokeWidth=1).encode(y="y:Q")
    t = alt.Chart(d).mark_text(align="right", baseline="bottom", dx=-2, dy=-3, color=INK_2, fontSize=11).encode(
        y="y:Q", x=alt.value("width"), text="label:N")
    return alt.layer(r, t)


def area(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, color: str = SERIES[0],
         height: int = 230, rule: float | None = None, rule_label: str = "") -> alt.Chart:
    base = alt.Chart(df).encode(x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(grid=False, tickCount=8)))
    fill = base.mark_area(color=color, opacity=0.14, interpolate="monotone").encode(
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(tickCount=5)))
    line = base.mark_line(color=color, strokeWidth=2, interpolate="monotone").encode(y=f"{y}:Q")
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", clear="pointerout", empty=False)
    catcher = base.mark_rule(strokeWidth=12, opacity=0).encode(
        tooltip=[alt.Tooltip(f"{x}:Q", title=x_title, format=",.0f"),
                 alt.Tooltip(f"{y}:Q", title=y_title, format=",.2f")]).add_params(hover)
    cross = base.mark_rule(color=AXIS).transform_filter(hover)
    dot = line.mark_point(filled=True, size=50, color=color, stroke="white", strokeWidth=1.5,
                          opacity=1).transform_filter(hover)
    layers = [fill, line, cross, dot, catcher]
    if rule is not None:
        layers.insert(0, _rule(rule, rule_label))
    return _style(alt.layer(*layers), height)


def latency_bars(win: pd.DataFrame, deadline: float, selected: int | None, height: int = 240) -> alt.Chart:
    """One bar per window, green when on time and red when late; the deadline as a dashed rule.
    Click a bar to select that window (selection name: pick)."""
    d = win.copy()
    d["result"] = d["on_time"].map({True: "On time", False: "Late"})
    d["is_sel"] = d["window"] == selected
    pick = alt.selection_point(name="pick", fields=["window"], on="click", empty=False)
    bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, stroke="white", strokeWidth=1).encode(
        x=alt.X("window:O", title="window", axis=alt.Axis(labelAngle=0, grid=False,
                                                         values=_thin_ticks(d["window"].tolist()))),
        y=alt.Y("latency_s:Q", title="seconds after the window closed",
                scale=alt.Scale(domain=[0, max(deadline * 1.15, float(d["latency_s"].max()) * 1.1)]),
                axis=alt.Axis(tickCount=5)),
        color=alt.Color("result:N", scale=alt.Scale(domain=["On time", "Late"], range=[GOOD, BAD]),
                        legend=alt.Legend(symbolType="square", symbolStrokeWidth=0)),
        opacity=alt.condition("datum.is_sel", alt.value(1.0), alt.value(0.5)),
        tooltip=[alt.Tooltip("window:O", title="window"), alt.Tooltip("latency_s:Q", title="published after (s)", format=".2f"),
                 alt.Tooltip("n_items:Q", title="items"), alt.Tooltip("result:N", title="result"),
                 alt.Tooltip("guard_txt:N", title="deadline guard")],
    ).add_params(pick)
    return _style(alt.layer(_rule(deadline, f"deadline {deadline:g} s"), bars), height)


def _thin_ticks(xs: list, most: int = 20) -> list:
    if len(xs) <= most:
        return xs
    step = math.ceil(len(xs) / most)
    return xs[::step] + ([xs[-1]] if (len(xs) - 1) % step else [])


def share_bars(labels: Sequence[str], share: Sequence[float], lo: Sequence[float] | None,
               hi: Sequence[float] | None, height: int | None = None) -> alt.Chart:
    """Horizontal bars of class shares for one window, with the 95% interval as a whisker."""
    d = pd.DataFrame({"label": list(labels), "share": [float(s) for s in share]})
    d["txt"] = d["share"].map(lambda v: f"{v:.0%}")
    if lo is not None and hi is not None:
        d["lo"], d["hi"] = list(lo), list(hi)
        d["ci"] = [f"{a:.0%} – {b:.0%}" for a, b in zip(lo, hi)]
    else:
        d["lo"], d["hi"], d["ci"] = d["share"], d["share"], "–"
    y = alt.Y("label:N", sort=list(labels), title=None, axis=alt.Axis(domain=False, ticks=False, labelLimit=220,
                                                                      labelColor=INK, labelFontSize=12))
    tips = [alt.Tooltip("label:N", title="class"), alt.Tooltip("share:Q", title="share", format=".1%"),
            alt.Tooltip("ci:N", title="95% interval")]
    color = alt.Color("label:N", scale=alt.Scale(domain=list(labels), range=SERIES[: len(labels)]), legend=None)
    bars = alt.Chart(d).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, height={"band": 0.6}).encode(
        y=y, x=alt.X("share:Q", title="share of items", scale=alt.Scale(domain=[0, 1]),
                     axis=alt.Axis(format="%", tickCount=5)), color=color, tooltip=tips)
    whisk = alt.Chart(d).mark_rule(color=INK, strokeWidth=1.5).encode(y=y, x="lo:Q", x2="hi:Q", tooltip=tips)
    caps = alt.layer(*[alt.Chart(d).mark_tick(color=INK, thickness=1.5, size=10).encode(y=y, x=f"{c}:Q")
                       for c in ("lo", "hi")])
    text = alt.Chart(d).mark_text(align="left", dx=8, color=INK, fontSize=12, fontWeight=500).encode(
        y=y, x="hi:Q", text="txt:N")
    return _style(alt.layer(bars, whisk, caps, text), height or 44 * len(labels) + 30)


def share_stack(win: pd.DataFrame, labels: Sequence[str], height: int = 240) -> alt.Chart:
    rows = []
    for _, r in win.iterrows():
        for lab, p in zip(labels, r["proportions"]):
            rows.append({"window": int(r["window"]), "class": lab, "share": float(p)})
    d = pd.DataFrame(rows)
    order = {lab: i for i, lab in enumerate(labels)}
    d["o"] = d["class"].map(order)
    return _style(alt.Chart(d).mark_bar(stroke="#f7f6f2", strokeWidth=1.5).encode(
        x=alt.X("window:O", title="window", axis=alt.Axis(labelAngle=0, values=_thin_ticks(sorted(d["window"].unique().tolist())))),
        y=alt.Y("share:Q", stack="normalize", title="share of items", axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("class:N", scale=alt.Scale(domain=list(labels), range=SERIES[: len(labels)]),
                        legend=alt.Legend(symbolType="square", symbolStrokeWidth=0, labelLimit=200)),
        order=alt.Order("o:Q"),
        tooltip=[alt.Tooltip("window:O"), alt.Tooltip("class:N"), alt.Tooltip("share:Q", format=".1%")],
    ), height)
