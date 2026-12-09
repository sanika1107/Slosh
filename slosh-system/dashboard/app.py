"""Live monitor for a SLOSH run.

    streamlit run dashboard/app.py

Reads the run folder that the engine writes to (telemetry.jsonl and windows.jsonl), so it
works for a live run and for finished ones. The header shows which data and which model servers
produced the run; the Compare section overlays two runs (e.g. reference-only against SLOSH on the
same excerpt). No post text is ever shown: the engine does not keep it.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slosh.runlog import read_jsonl  # noqa: E402
from slosh.tasks import TASKS  # noqa: E402

st.set_page_config(page_title="SLOSH monitor", layout="wide")
st.markdown("<style>div.block-container{padding-top:1.5rem;}</style>", unsafe_allow_html=True)

runs_root = pathlib.Path(os.environ.get("SLOSH_RUNS_DIR", ROOT / "runs"))
runs = sorted((p.parent for p in runs_root.rglob("telemetry.jsonl")), key=lambda p: p.stat().st_mtime, reverse=True)
if not runs:
    st.info("No runs yet. Start one with `python -m slosh.run` and this page will pick it up.")
    st.stop()


def read_json(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


names = [str(p.relative_to(runs_root)) for p in runs]
choice = st.sidebar.selectbox("Run", names, index=0)
auto = st.sidebar.checkbox("Refresh every 2 s", value=os.environ.get("SLOSH_DASHBOARD_REFRESH", "1") != "0")
run = runs_root / choice

cfg = read_json(run / "run_config.json")
meta = read_json(run / "run_meta.json")
sched = read_json(run / "schedule.json")
task = TASKS.get(cfg.get("dataset", {}).get("task", "ag_news"), TASKS["ag_news"])
labels = list(task.labels)
deadline = float(cfg.get("window", {}).get("deadline_s", 10))
tel = pd.DataFrame(read_jsonl(run / "telemetry.jsonl"))
win = pd.DataFrame(read_jsonl(run / "windows.jsonl"))

st.subheader(f"{choice}")
st.caption(f"policy {cfg.get('policy', {}).get('name')} · workload {cfg.get('workload', {}).get('kind')} · "
           f"window {cfg.get('window', {}).get('length_s')} s · deadline {deadline:g} s after close")

# ---- provenance: which data and which model servers produced this run (R-DSH-1)
ds = cfg.get("dataset", {})
source = meta.get("dataset_source") or ds.get("source", "?")
trace = meta.get("trace") if meta else (ds.get("trace", {}) or {}).get("eval") if source == "trace" else None
mode = "replay" if (run / "schedule.json").exists() else "live (no replayer schedule)"
models = cfg.get("models", {})
lines = []
for tier, role in (("2", "small LLM"), ("3", "reference LLM")):
    name = (meta.get("models") or {}).get(tier) or models.get(f"tier{tier}", {}).get("model", "?")
    url = (meta.get("base_urls") or {}).get(tier) or models.get(f"tier{tier}", {}).get("base_url", "?")
    lines.append(f"tier {tier} ({role}): **{name}** at `{url}`")
excerpt = ""
if sched.get("label"):
    excerpt = f" · excerpt **{sched['label']}**" + (f" at speed {float(sched['speed']):.3g}" if sched.get("speed") else "")
st.markdown(f"data source **{source}**" + (f" · recording **{trace}**" if trace else "") + excerpt +
            f" · mode **{mode}**  \n" + "  \n".join(lines) +
            ("" if meta else "  \n_run in progress: details from run_config.json_"))

c = st.columns(5)
emitted = int((win["status"] == "emitted").sum()) if not win.empty and "status" in win else 0
on_time = float((win["latency_s"] <= deadline).mean()) if not win.empty and "latency_s" in win else float("nan")
c[0].metric("Windows emitted", emitted)
c[1].metric("On time", "–" if win.empty else f"{on_time:.0%}")
c[2].metric("Needed the guard", int(win["guard"].sum()) if not win.empty and "guard" in win else 0)
c[3].metric("LLM backlog", "–" if tel.empty or "backlog" not in tel else f"{tel['backlog'].iloc[-1]:.1f} s")
if not tel.empty and "mean_pi" in tel and tel["mean_pi"].notna().any():
    c[4].metric("Keep prob. / audit rate", f"{tel['mean_pi'].dropna().iloc[-1]:.2f} / {tel['mean_alpha'].iloc[-1]:.2f}")
elif not tel.empty and "drop_prob" in tel:
    c[4].metric("Shed probability", f"{tel['drop_prob'].iloc[-1]:.2f}")

left, right = st.columns(2)
if not tel.empty and {"t", "arrivals", "done2", "done3", "backlog"} <= set(tel.columns):
    t = tel.set_index("t")
    left.markdown("**Arrivals and LLM calls per second**")
    left.line_chart(t[["arrivals", "done2", "done3"]].rename(
        columns={"arrivals": "arrivals", "done2": "small LLM", "done3": "reference LLM"}).rolling(5, min_periods=1).mean())
    right.markdown("**Backlog of LLM work (seconds)**")
    right.line_chart(t[["backlog"]])
if not win.empty and {"latency_s", "proportions", "n_items"} <= set(win.columns):
    left.markdown("**Result latency per window (s) vs deadline**")
    lat = win[["latency_s"]].copy()
    lat["deadline"] = deadline
    left.bar_chart(lat)
    right.markdown("**Reported class shares per window**")
    props = pd.DataFrame(win["proportions"].tolist(), columns=labels)
    right.line_chart(props)
    last = win.iloc[-1]
    n = max(int(last["n_items"]), 1)
    table = pd.DataFrame({"label": labels, "share": last["proportions"]})
    if last.get("ci_lo") is not None:
        table["95% interval"] = [f"{max(lo / n, 0):.2f} – {min(hi / n, 1):.2f}"
                                 for lo, hi in zip(last["ci_lo"], last["ci_hi"])]
    st.markdown(f"**Latest window** ({int(last['n_items'])} items, emitted {last['latency_s']:.1f} s after close"
                f"{', deadline guard used' if last.get('guard') else ''})")
    st.dataframe(table, hide_index=True, use_container_width=True)


# ---- Compare two runs (R-DSH-2)
def aligned(r: pathlib.Path):
    """Telemetry and windows on a shared clock: seconds since the replay start if the run has a
    schedule, else seconds since the engine became ready."""
    s = read_json(r / "schedule.json")
    start = s.get("start_epoch")
    t = pd.DataFrame(read_jsonl(r / "telemetry.jsonl"))
    w = pd.DataFrame(read_jsonl(r / "windows.jsonl"))
    if not t.empty and "backlog" in t:
        t["x"] = (t["ts"] - start) if start is not None and "ts" in t else t["t"]
    if not w.empty and "latency_s" in w:
        w["x"] = (w["end"] - start) if start is not None else (w["end"] - w["end"].min())
    return t, w


st.divider()
st.markdown("### Compare two runs")
if len(names) < 2:
    st.caption("Needs at least two runs.")
else:
    ca, cb = st.columns(2)
    run_a = ca.selectbox("Run A", names, index=min(1, len(names) - 1), key="cmp_a")
    run_b = cb.selectbox("Run B", names, index=0, key="cmp_b")
    ta, wa = aligned(runs_root / run_a)
    tb, wb = aligned(runs_root / run_b)
    backlog = pd.concat([d.set_index("x")["backlog"].rename(n) for d, n in ((ta, run_a), (tb, run_b))
                         if not d.empty and "x" in d], axis=1)
    latency = pd.concat([d.set_index("x")["latency_s"].rename(n) for d, n in ((wa, run_a), (wb, run_b))
                         if not d.empty and "x" in d], axis=1)
    l2, r2 = st.columns(2)
    l2.markdown("**LLM backlog (s)** — seconds since the replay start (or engine start for live runs)")
    if not backlog.empty:
        l2.line_chart(backlog.sort_index().interpolate(limit_area="inside"))
    r2.markdown(f"**Window latency (s)** with the deadline ({deadline:g} s)")
    if not latency.empty:
        lat2 = latency.sort_index()
        lat2["deadline"] = deadline
        r2.line_chart(lat2.interpolate(limit_area="inside"))
    keys = ["slo_violation_rate", "latency_p99_s", "tv_mean", "ci_coverage", "tier3_calls_per_1k"]
    rows = []
    for n in (run_a, run_b):
        s = read_json(runs_root / n / "summary.json")
        rows.append({"run": n, **{k: s.get(k, "") for k in keys}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Blank cells: the run has not been evaluated yet (python -m slosh.evaluate runs/<run>).")

if auto:
    time.sleep(2)
    st.rerun()
