"""Live monitor for a SLOSH run.

    streamlit run dashboard/app.py

Reads the run folder that the engine writes to (telemetry.jsonl and windows.jsonl), so it
works for a live run and for finished ones. The page has four tabs: Overview (the stream and the
LLM backlog), Windows (each published result; click one to inspect it), Compare (two runs on a
shared clock) and Run details (which data and which model servers produced the run). No post
text is ever shown: the engine does not keep it.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from datetime import datetime

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))
from slosh.runlog import read_jsonl  # noqa: E402
from slosh.tasks import TASKS  # noqa: E402
import importlib  # noqa: E402
import ui  # noqa: E402
import about  # noqa: E402
ui = importlib.reload(ui)  # pick up style edits without restarting the server
about = importlib.reload(about)

st.set_page_config(page_title="SLOSH monitor", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

LIVE_AFTER_S = 30  # a run without run_meta.json whose telemetry changed this recently counts as running
runs_root = pathlib.Path(os.environ.get("SLOSH_RUNS_DIR", ROOT / "runs"))
runs = sorted((p.parent for p in runs_root.rglob("telemetry.jsonl")), key=lambda p: p.stat().st_mtime, reverse=True)


def read_json(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def run_status(r: pathlib.Path) -> tuple[str, str, bool]:
    """(label, colour, pulsing) for a run folder."""
    meta = read_json(r / "run_meta.json")
    if meta:
        return ("Failed", ui.BAD, False) if meta.get("error") else ("Finished", ui.INK_2, False)
    age = time.time() - (r / "telemetry.jsonl").stat().st_mtime
    return ("Running", ui.GOOD, True) if age < LIVE_AFTER_S else ("Stopped early", ui.WARN, False)


st.sidebar.markdown('<div class="sl-brand"><b>SLOSH</b> · stream monitor</div>', unsafe_allow_html=True)

if not runs:
    st.markdown('<div class="sl-title"><h2>No runs yet</h2></div>', unsafe_allow_html=True)
    ui.empty("This page lists every folder under <code>runs/</code> that has a <code>telemetry.jsonl</code>. "
             "Start a run in another terminal and it will show up here within a couple of seconds:<br><br>"
             "<code>python -m slosh.run --config configs/mac.yaml</code><br><br>"
             "Want to try it without models? <code>bash scripts/smoke_test.sh</code> makes a short test run.")
    st.divider()
    about.render()
    time.sleep(2)
    st.rerun()

names = [str(p.relative_to(runs_root)) for p in runs]
status_of = {n: run_status(runs_root / n) for n in names}
mtime_of = {n: (runs_root / n / "telemetry.jsonl").stat().st_mtime for n in names}

# ---- sidebar: pick a run
st.sidebar.markdown("")
query = st.sidebar.text_input("Find a run", placeholder="name, policy or workload…", label_visibility="collapsed")
shown = [n for n in names if query.lower() in n.lower()] or names
if query and shown is names:
    st.sidebar.caption("No run matches; showing all.")


def fmt_run(n: str) -> str:
    lab, _, _ = status_of[n]
    mark = "●" if lab == "Running" else "○"
    return f"{mark} {n}  ·  {ui.ago(time.time() - mtime_of[n])}"


choice = st.sidebar.selectbox("Run", shown, index=0, format_func=fmt_run,
                              help="Newest first. ● marks a run that is still writing telemetry.")
run = runs_root / choice
status, status_color, pulsing = status_of[choice]

cfg = read_json(run / "run_config.json")
meta = read_json(run / "run_meta.json")
sched = read_json(run / "schedule.json")
summary = read_json(run / "summary.json")
task = TASKS.get(cfg.get("dataset", {}).get("task", "ag_news"), TASKS["ag_news"])
labels = list(task.labels)
deadline = float(cfg.get("window", {}).get("deadline_s", 10))
win_len = cfg.get("window", {}).get("length_s")
policy = cfg.get("policy", {}).get("name", "?")
workload = cfg.get("workload", {}).get("kind", "?")
tel = pd.DataFrame(read_jsonl(run / "telemetry.jsonl"))
win = pd.DataFrame(read_jsonl(run / "windows.jsonl"))

started = meta.get("start_ts") or (tel["ts"].iloc[0] if not tel.empty and "ts" in tel else None)
st.sidebar.markdown(
    f'<div class="sl-run">{ui.chip(status, status_color, pulsing)}<br>'
    f"policy <b>{ui.esc(policy)}</b><br>workload <b>{ui.esc(workload)}</b><br>"
    f"task <b>{ui.esc(task.name)}</b><br>"
    + (f"started <b>{datetime.fromtimestamp(started):%d %b %H:%M:%S}</b>" if started else "")
    + "</div>", unsafe_allow_html=True)

st.sidebar.markdown("")
auto = st.sidebar.toggle("Follow live runs", value=os.environ.get("SLOSH_DASHBOARD_REFRESH", "1") != "0",
                         help="Reloads every 2 s while the selected run is still going. Finished runs are not reloaded.")
st.sidebar.caption("New here? Open the **About** tab for what SLOSH is and how to read this page.")
with st.sidebar.expander("Quick guide"):
    st.markdown(
        f"""
Items arrive on a Kafka topic. A fast **proxy** labels every item; the controller decides which
ones also go to the **small LLM** and which to the **reference LLM**.

Every **window** ({win_len or '?'} s of items) produces one result: the share of items in each class,
with a 95% interval. A result is **on time** if it is published within **{deadline:g} s** of the
window closing.

**Backlog** is the LLM work already queued, in seconds. When it grows past the free budget the
controller sends fewer items to the LLMs (lower *keep probability*).

The **deadline guard** publishes a window early, from what is ready, when the deadline is near.
""")

# ---- derived numbers
has_win = not win.empty and "latency_s" in win
if has_win:
    win = win.reset_index(drop=True)
    win["window"] = range(1, len(win) + 1)
    win["on_time"] = win["latency_s"] <= deadline
    win["guard"] = win["guard"].fillna(False).astype(bool) if "guard" in win else False
    win["guard_txt"] = win["guard"].map({True: "used", False: "not needed"})
emitted = int((win["status"] == "emitted").sum()) if has_win and "status" in win else 0
late = int((~win["on_time"]).sum()) if has_win else 0
on_time = float(win["on_time"].mean()) if has_win else float("nan")
guards = int(win["guard"].sum()) if has_win else 0
has_tel = not tel.empty and "t" in tel

# ---- header
st.markdown(
    f'<div class="sl-title"><h2>{ui.esc(choice)}</h2>'
    f'{ui.chip(status, status_color, pulsing)}</div>'
    f'<div class="sl-sub">policy {ui.esc(policy)} · workload {ui.esc(workload)} · window {ui.esc(win_len)} s · '
    f"deadline {deadline:g} s after close</div>", unsafe_allow_html=True)


def facts() -> list[str]:
    """Short headline facts about the run, each with a dot so they wrap item by item."""
    def fact(text: str, color: str = ui.INK_2) -> str:
        return f'<span class="sl-fact"><span class="sl-dot" style="background:{color}"></span>{text}</span>'
    if not has_win:
        if status == "Running":
            return [fact(f"Waiting for the first window: windows close every {win_len or '?'} s "
                         f"and are published within {deadline:g} s", ui.GOOD)]
        return [fact("This run did not publish any windows", ui.WARN)]
    out = []
    if late == 0:
        out.append(fact(f"<b>All {emitted} windows</b> published within the {deadline:g} s deadline", ui.GOOD))
    else:
        out.append(fact(f"<b>{late} of {emitted} windows</b> missed the {deadline:g} s deadline", ui.BAD))
    if guards:
        out.append(fact(f"Deadline guard stepped in <b>{guards}×</b>", ui.WARN))
    calls, items = meta.get("calls") or {}, meta.get("items_received")
    if items and calls:
        out.append(fact(f"Reference LLM labelled <b>{calls.get('3', 0) / max(items, 1):.0%}</b> of {items:,} items"))
    if summary.get("tv_mean") is not None:
        out.append(fact(f"Error vs offline reference labels <b>{summary['tv_mean']:.1%}</b>"))
    return out


st.markdown('<div class="sl-facts">' + ''.join(facts()) + '</div>', unsafe_allow_html=True)

# ---- stat cards
c = []
c.append(ui.card("Windows published", f"{emitted}",
                 foot=(f"latest {win['latency_s'].iloc[-1]:.1f} s after close" if has_win else "none yet"),
                 help="Windows whose result has been written to the results topic."))
if has_win:
    c.append(ui.card("On time", f"{on_time:.0%}", dot=ui.GOOD if late == 0 else ui.BAD,
                     foot="no late windows" if late == 0 else f"{late} late",
                     help=f"Share of windows published within {deadline:g} s of closing.",
                     spark=ui.sparkline(win["latency_s"].tolist(), ui.GOOD if late == 0 else ui.BAD)))
else:
    c.append(ui.card("On time", "–", foot="no windows yet", help=f"Share of windows published within {deadline:g} s."))
c.append(ui.card("Deadline guard", f"{guards}", foot="times used",
                 help="How often a window was published early, from the work that was ready, to meet the deadline."))
if has_tel and "backlog" in tel:
    c.append(ui.card("LLM backlog", f"{tel['backlog'].iloc[-1]:.1f}", unit="s",
                     foot=f"peak {tel['backlog'].max():.1f} s", spark=ui.sparkline(tel["backlog"].tolist()),
                     help="Seconds of LLM work already queued."))
else:
    c.append(ui.card("LLM backlog", "–", help="Seconds of LLM work already queued."))
if has_tel and "mean_pi" in tel and tel["mean_pi"].notna().any():
    c.append(ui.card("Keep prob. / audit rate", f"{tel['mean_pi'].dropna().iloc[-1]:.2f} / {tel['mean_alpha'].iloc[-1]:.2f}",
                     foot="from the controller, last second",
                     spark=ui.sparkline(tel["mean_pi"].dropna().tolist(), ui.SERIES[0]),
                     help="Keep probability: chance an item goes to an LLM. Audit rate: chance it also goes to the reference LLM."))
elif has_tel and "drop_prob" in tel:
    c.append(ui.card("Shed probability", f"{tel['drop_prob'].iloc[-1]:.2f}", help="Chance an item is shed."))
ui.cards(c)

tab_flow, tab_win, tab_cmp, tab_info, tab_about = st.tabs(["Overview", "Windows", "Compare", "Run details", "About"])

# ---- Overview: the stream, backlog and controller
with tab_flow:
    if not has_tel or not {"arrivals", "done2", "done3", "backlog"} <= set(tel.columns):
        ui.empty("<b>No telemetry yet.</b> The engine writes a line every second once it is ready.")
    else:
        span = st.segmented_control("Time range", ["All", "Last 5 min", "Last 1 min"], default="All",
                                    key="span", label_visibility="collapsed")
        t = tel.copy()
        if span and span != "All":
            t = t[t["t"] >= t["t"].max() - (300 if span == "Last 5 min" else 60)]
        t["Items arriving"] = t["arrivals"].rolling(5, min_periods=1).mean()
        t["Small LLM calls"] = t["done2"].rolling(5, min_periods=1).mean()
        t["Reference LLM calls"] = t["done3"].rolling(5, min_periods=1).mean()
        left, right = st.columns(2, gap="large")
        with left:
            ui.section("Arrivals and LLM calls", "per second, 5 s rolling mean · hover for values")
            st.altair_chart(ui.lines(t, "t", "seconds since start", "per second",
                                     ["Items arriving", "Small LLM calls", "Reference LLM calls"], y_format=".1f"),
                            width="stretch")
        with right:
            free = float(t["free_backlog"].iloc[-1]) if "free_backlog" in t and t["free_backlog"].notna().any() else None
            ui.section("LLM backlog", "seconds of queued work"
                       + (f" · the controller starts shedding above {free:g} s" if free else ""))
            st.altair_chart(ui.area(t, "t", "backlog", "seconds since start", "backlog (s)", rule=free,
                                    rule_label=f"free budget {free:g} s" if free else ""), width="stretch")
        if "mean_pi" in t and t["mean_pi"].notna().any():
            left, right = st.columns(2, gap="large")
            with left:
                t["Keep probability"], t["Audit rate"] = t["mean_pi"], t.get("mean_alpha")
                ui.section("Controller decisions", "probability that an item goes to an LLM, and to the reference LLM")
                st.altair_chart(ui.lines(t, "t", "seconds since start", "probability", ["Keep probability", "Audit rate"],
                                         colors=[ui.SERIES[0], ui.SERIES[1]], y_domain=(0, 1)), width="stretch")
            if {"q2", "q3"} <= set(t.columns):
                with right:
                    t["Small LLM queue"], t["Reference LLM queue"] = t["q2"], t["q3"]
                    ui.section("Queue length", "items waiting for each LLM")
                    st.altair_chart(ui.lines(t, "t", "seconds since start", "items",
                                             ["Small LLM queue", "Reference LLM queue"],
                                             colors=[ui.SERIES[1], ui.SERIES[2]], y_format=".0f"),
                                    width="stretch")

# ---- Windows: latency, per-window results, table
with tab_win:
    if not has_win or not {"proportions", "n_items"} <= set(win.columns):
        ui.empty(f"<b>No windows published yet.</b> The first one closes {win_len or '?'} s after the stream "
                 f"starts and is published within {deadline:g} s.")
    else:
        prev = st.session_state.get("picked")
        sel = prev if prev in win["window"].tolist() else int(win["window"].iloc[-1])
        left, right = st.columns([3, 2], gap="large")
        with left:
            ui.section("Result latency per window", "click a bar to inspect that window")
            ev = st.altair_chart(ui.latency_bars(win, deadline, sel), width="stretch",
                                 on_select="rerun", key=f"lat_pick_{st.session_state.get('pick_ver', 0)}",
                                 selection_mode="pick")
            picked = (getattr(ev, "selection", None) or {}).get("pick") if ev else None
            if picked:
                new = int(picked[0]["window"])
                if new != sel:
                    st.session_state["picked"] = sel = new
                    st.rerun()
        with right:
            w = win[win["window"] == sel].iloc[0]
            n = max(int(w["n_items"]), 1)
            lo = hi = None
            if w.get("ci_lo") is not None and isinstance(w.get("ci_lo"), list):
                lo = [max(x / n, 0) for x in w["ci_lo"]]
                hi = [min(x / n, 1) for x in w["ci_hi"]]
            is_last = sel == int(win["window"].iloc[-1])
            st.markdown(
                f'<div class="sl-h">Window {sel}{" (latest)" if is_last else ""}</div>'
                f'<div class="sl-hint">{int(w["n_items"])} items · published {w["latency_s"]:.1f} s after close · '
                f'{"<b>on time</b>" if w["on_time"] else "<b>late</b>"}'
                f'{" · deadline guard used" if w["guard"] else ""}</div>', unsafe_allow_html=True)
            st.altair_chart(ui.share_bars(labels, w["proportions"], lo, hi), width="stretch")
            if not is_last and st.button("Back to latest window", type="tertiary"):
                st.session_state["picked"] = None
                st.session_state["pick_ver"] = st.session_state.get("pick_ver", 0) + 1  # clears the chart's click
                st.rerun()
        ui.section("Class shares over time", "each bar is one window · hover for exact shares")
        st.altair_chart(ui.share_stack(win, labels), width="stretch")

        ui.section("All windows")
        table = pd.DataFrame({
            "window": win["window"],
            "closed at": pd.to_datetime(win["end"], unit="s").dt.strftime("%H:%M:%S") if "end" in win else "",
            "items": win["n_items"].astype(int),
            "published after (s)": win["latency_s"].round(2),
            "on time": win["on_time"],
            "guard": win["guard"],
            "top class": [labels[int(i)] if i is not None and int(i) < len(labels) else "–"
                          for i in win.get("top_label", [None] * len(win))],
            "top share": [max(p) if p else 0 for p in win["proportions"]],
        })
        st.dataframe(table, hide_index=True, width="stretch", height=min(38 * len(table) + 40, 420),
                     column_config={
                         "top share": st.column_config.ProgressColumn("top share", format="percent", min_value=0,
                                                                     max_value=1),
                         "published after (s)": st.column_config.NumberColumn(format="%.2f"),
                         "on time": st.column_config.CheckboxColumn("on time"),
                         "guard": st.column_config.CheckboxColumn("guard used"),
                     })
        st.download_button("Download windows as CSV", table.to_csv(index=False).encode(),
                           file_name=f"{choice.replace('/', '_')}_windows.csv", mime="text/csv", type="secondary")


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


# metric key -> (label, format, which is better: "low", "high" or a target value)
CMP_KEYS = {
    "slo_violation_rate": ("Late windows", "{:.1%}", "low"),
    "latency_p99_s": ("Latency, 99th percentile", "{:.2f} s", "low"),
    "tv_mean": ("Mean error vs reference", "{:.2%}", "low"),
    "ci_coverage": ("Interval coverage (aim 95%)", "{:.1%}", 0.95),
    "tier3_calls_per_1k": ("Reference LLM calls per 1k items", "{:,.0f}", "low"),
}


def compare_takeaway(run_a: str, run_b: str, sa: dict, sb: dict) -> str:
    """One plain paragraph saying what this pair of runs can show, and what it does show."""
    ca, cb = read_json(runs_root / run_a / "run_config.json"), read_json(runs_root / run_b / "run_config.json")
    pa, pb = ca.get("policy", {}).get("name", "?"), cb.get("policy", {}).get("name", "?")
    wa_, wb_ = ca.get("workload", {}).get("kind", "?"), cb.get("workload", {}).get("kind", "?")
    if not sa or not sb:
        return "One of these runs has not been evaluated yet, so there is nothing to compare beyond the charts below."
    if wa_ != wb_:
        return (f"These runs used different workloads (<b>{ui.esc(wa_)}</b> vs <b>{ui.esc(wb_)}</b>), so differences "
                "come from the traffic as much as from the policy. Compare runs on the same workload.")
    if pa == pb:
        return (f"Both runs use <b>{ui.esc(pa)}</b> on the <b>{ui.esc(wa_)}</b> workload, so this checks that results "
                f"<b>repeat</b>: late windows {sa.get('slo_violation_rate', 0):.0%} vs {sb.get('slo_violation_rate', 0):.0%}, "
                f"error {sa.get('tv_mean', 0):.1%} vs {sb.get('tv_mean', 0):.1%}. To see what SLOSH saves, compare it "
                "with a <code>reference_only</code> run, where every item goes to the big model.")
    r3a, r3b = sa.get("tier3_calls_per_1k"), sb.get("tier3_calls_per_1k")
    msg = f"<b>{ui.esc(pa)}</b> (A) against <b>{ui.esc(pb)}</b> (B) on the <b>{ui.esc(wa_)}</b> workload. "
    if r3a and r3b:
        cheap, dear = ("A", "B") if r3a < r3b else ("B", "A")
        saved = 1 - min(r3a, r3b) / max(r3a, r3b)
        msg += f"{cheap} makes <b>{saved:.0%} fewer</b> reference LLM calls than {dear}. "
    msg += (f"Late windows {sa.get('slo_violation_rate', 0):.0%} vs {sb.get('slo_violation_rate', 0):.0%}; "
            f"error {sa.get('tv_mean', 0):.1%} vs {sb.get('tv_mean', 0):.1%}.")
    return msg


def swap_runs():
    st.session_state["cmp_a"], st.session_state["cmp_b"] = st.session_state["cmp_b"], st.session_state["cmp_a"]


with tab_cmp:
    st.markdown("### Compare two runs")
    if len(names) < 2:
        ui.empty("Needs at least two runs. Typical pairing: <code>reference_only</code> and <code>slosh</code> "
                 "on the same workload.")
    else:
        ca, cs, cb = st.columns([10, 1, 10], vertical_alignment="bottom")
        run_a = ca.selectbox("Run A", names, index=min(1, len(names) - 1), key="cmp_a")
        cs.button("⇄", on_click=swap_runs, help="Swap A and B", width="stretch")
        run_b = cb.selectbox("Run B", names, index=0, key="cmp_b")
        sa, sb = read_json(runs_root / run_a / "summary.json"), read_json(runs_root / run_b / "summary.json")
        st.markdown(f'<div class="sl-callout">{compare_takeaway(run_a, run_b, sa, sb)}</div>', unsafe_allow_html=True)

        rows_html = []
        for k, (lab, fmt, better) in CMP_KEYS.items():
            va, vb = sa.get(k), sb.get(k)
            fa = fmt.format(va) if isinstance(va, (int, float)) else "–"
            fb = fmt.format(vb) if isinstance(vb, (int, float)) else "–"
            win_a = win_b = False
            note = ""
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va != vb:
                if better == "low":
                    win_a, win_b = va < vb, vb < va
                elif better == "high":
                    win_a, win_b = va > vb, vb > va
                else:
                    win_a, win_b = abs(va - better) < abs(vb - better), abs(vb - better) < abs(va - better)
                note = "A is better" if win_a else "B is better"
            elif isinstance(va, (int, float)) and va == vb:
                note = "same"
            rows_html.append(
                f"<tr><td>{ui.esc(lab)}</td><td class='num{' win' if win_a else ''}'>{fa}</td>"
                f"<td class='num{' win' if win_b else ''}'>{fb}</td><td><span class='note'>{note}</span></td></tr>")
        st.markdown(
            f"<table class='sl-cmp'><tr><th>metric</th><th>A · {ui.esc(run_a)}</th><th>B · {ui.esc(run_b)}</th>"
            f"<th></th></tr>{''.join(rows_html)}</table>", unsafe_allow_html=True)
        st.caption("Blank cells: the run has not been evaluated yet (python -m slosh.evaluate runs/<run>).")

        ta, wa = aligned(runs_root / run_a)
        tb, wb = aligned(runs_root / run_b)
        label_a, label_b = f"A · {run_a}", f"B · {run_b}"
        backlog = pd.concat([d.set_index("x")["backlog"].rename(n) for d, n in ((ta, label_a), (tb, label_b))
                             if not d.empty and "x" in d], axis=1)
        latency = pd.concat([d.set_index("x")["latency_s"].rename(n) for d, n in ((wa, label_a), (wb, label_b))
                             if not d.empty and "x" in d], axis=1)
        l2, r2 = st.columns(2, gap="large")
        with l2:
            ui.section("LLM backlog (s)", "seconds since the replay start (or engine start for live runs)")
            if not backlog.empty:
                b = backlog.groupby(level=0).mean().sort_index().interpolate(limit_area="inside")
                b = b.loc[:, ~b.columns.duplicated()].reset_index().rename(columns={"index": "x"})
                st.altair_chart(ui.lines(b, "x", "seconds", "backlog (s)", list(b.columns[1:])),
                                width="stretch")
        with r2:
            ui.section(f"Window latency (s) with the deadline ({deadline:g} s)", "one point per window")
            if not latency.empty:
                lt = latency.groupby(level=0).mean().sort_index().interpolate(limit_area="inside")
                lt = lt.loc[:, ~lt.columns.duplicated()].reset_index().rename(columns={"index": "x"})
                st.altair_chart(ui.lines(lt, "x", "seconds", "latency (s)", list(lt.columns[1:]), rule=deadline,
                                         rule_label=f"deadline {deadline:g} s"), width="stretch")

# ---- Run details: provenance (R-DSH-1)
with tab_info:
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
    ui.section("Where this run's data and labels came from")
    st.markdown(f"data source **{source}**" + (f" · recording **{trace}**" if trace else "") + excerpt +
                f" · mode **{mode}**  \n" + "  \n".join(lines) +
                ("" if meta else "  \n_run in progress (or stopped before finishing): details from run_config.json_"))

    if meta:
        calls, busy, fails = meta.get("calls") or {}, meta.get("busy_s") or {}, meta.get("failures") or {}
        dur = (meta.get("end_ts") or 0) - (meta.get("start_ts") or 0)
        facts = {
            "items received": f"{meta.get('items_received', 0):,}",
            "duration": f"{dur / 60:.1f} min" if dur > 0 else "–",
            "small LLM calls": f"{calls.get('2', 0):,} · busy {busy.get('2', 0):.0f} s · {fails.get('2', 0)} failed",
            "reference LLM calls": f"{calls.get('3', 0):,} · busy {busy.get('3', 0):.0f} s · {fails.get('3', 0)} failed",
            "proxy updates": meta.get("proxy_updates", "–"),
            "controller V": meta.get("V_note") or meta.get("V", "–"),
        }
        if meta.get("error"):
            facts["error"] = meta["error"]
        st.markdown('<dl class="sl-dl">' + "".join(f"<dt>{ui.esc(k)}</dt><dd>{ui.esc(v)}</dd>" for k, v in facts.items())
                    + "</dl>", unsafe_allow_html=True)

    fig = run / "figures" / "run_overview.png"
    if fig.exists():
        with st.expander("Evaluation figure (from slosh.evaluate)"):
            st.image(str(fig), width="stretch")
    if summary:
        with st.expander("Evaluation summary (summary.json)"):
            st.json(summary, expanded=True)
    with st.expander("Full configuration (run_config.json)"):
        st.json(cfg, expanded=False)
    log = run / "engine.log"
    if log.exists():
        with st.expander("Engine log, last 40 lines"):
            st.code("".join(log.read_text(errors="replace").splitlines(keepends=True)[-40:]) or "(empty)",
                    language="text")

with tab_about:
    about.render()

if auto and status == "Running":
    time.sleep(2)
    st.rerun()
