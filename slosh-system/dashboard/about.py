"""The About tab: what SLOSH is, how it works, and how to read the monitor. Static text only."""
from __future__ import annotations

import streamlit as st

CSS = """
<style>
.ab { max-width: 60rem; color: #1d1d1b; font-size: 0.97rem; line-height: 1.65; }
.ab h3 { font-size: 1.15rem; font-weight: 600; margin: 1.8rem 0 0.4rem; padding: 0; }
.ab h3:first-child { margin-top: 0.4rem; }
.ab p { margin: 0.3rem 0 0.7rem; }
.ab .lead { font-size: 1.12rem; line-height: 1.6; margin-bottom: 1rem; }
.ab .muted { color: #66645e; }
.ab code { font-family: IBM Plex Mono, ui-monospace, Menlo, monospace; font-size: 0.85em; background: #ecebe5;
           padding: 0.05em 0.35em; border-radius: 4px; color: #3b3a36; }

/* pipeline */
.ab-flow { display: flex; align-items: stretch; gap: 0; margin: 0.8rem 0 0.4rem; flex-wrap: wrap; row-gap: 0.6rem; }
.ab-step { flex: 1 1 150px; background: #fff; border: 1px solid #e4e1d8; border-radius: 10px; padding: 0.7rem 0.8rem; }
.ab-step .n { font-family: IBM Plex Mono, ui-monospace, monospace; font-size: 0.72rem; color: #66645e; letter-spacing: 0.08em; }
.ab-step .t { font-weight: 600; font-size: 0.93rem; margin: 0.1rem 0 0.15rem; }
.ab-step .d { font-size: 0.82rem; color: #66645e; line-height: 1.45; }
.ab-arrow { flex: 0 0 26px; display: flex; align-items: center; justify-content: center; color: #a39f94; font-size: 1.1rem; }

/* two-column grid of short cards */
.ab-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 0.7rem; margin: 0.6rem 0; }
.ab-card { background: #fff; border: 1px solid #e4e1d8; border-radius: 10px; padding: 0.75rem 0.9rem; font-size: 0.88rem; }
.ab-card b { display: block; font-size: 0.93rem; margin-bottom: 0.15rem; }
.ab-card span { color: #66645e; line-height: 1.5; }

/* tables */
table.ab-t { width: 100%; border-collapse: collapse; font-size: 0.88rem; background: #fff; border: 1px solid #e4e1d8;
             border-radius: 10px; overflow: hidden; margin: 0.5rem 0 0.4rem; }
table.ab-t td, table.ab-t th { padding: 0.5rem 0.8rem; border-bottom: 1px solid #efece5; text-align: left; vertical-align: top; }
table.ab-t th { font-weight: 500; color: #66645e; font-size: 0.8rem; background: #faf9f6; }
table.ab-t tr:last-child td { border-bottom: none; }
table.ab-t td:first-child { white-space: nowrap; }
table.ab-t tr.hl td { background: #f2f7fe; }
</style>
"""

STEPS = [
    ("Stream", "Text items (headlines, posts) arrive on a Kafka topic, in bursts."),
    ("Proxy", "A fast classifier labels every item and says how sure it is."),
    ("Controller", "Each second, decides how many items the LLMs can afford, based on the backlog."),
    ("LLMs", "Chosen items go to a small LLM; a random sample is checked by the big reference LLM."),
    ("Window result", "Every window publishes class shares with a 95% interval, before the deadline."),
]

GLOSSARY = [
    ("Window", "A fixed slice of time (e.g. 20 s). Each window produces one published result."),
    ("Deadline", "How long after a window closes its result may take (e.g. 10 s). Later counts as late."),
    ("Reference LLM", "The large, slow, accurate model. Its labels are what results are measured against."),
    ("Small LLM", "A faster, cheaper model used for items the proxy is unsure about."),
    ("Backlog", "LLM work already queued, in seconds. Growing backlog means the LLMs are falling behind."),
    ("Keep probability", "Chance that an item is sent to an LLM at all. Falls during bursts."),
    ("Audit rate", "Chance that an item is also checked by the reference LLM. Keeps the estimate unbiased."),
    ("95% interval", "The range the true share is expected to fall in, 95 times out of 100."),
    ("Deadline guard", "Publishes a window from whatever is ready when its deadline is about to pass."),
    ("Error (TV)", "How far published shares are from the reference shares, from 0% (identical) up."),
]

POLICIES = [
    ("slosh", "The proposed method: proxy + controller + audits + unbiased estimate + deadline guard.", True),
    ("reference_only", "Every item to the big model. Most accurate per item, but falls behind in bursts.", False),
    ("static_cascade", "Proxy, then small LLM, then big LLM, using fixed confidence thresholds.", False),
    ("ocl_style", "The static cascade with a proxy that keeps learning. Adapts to cost, not to load.", False),
    ("load_adaptive", "Big LLM while it keeps up, then small LLM, then proxy. Simple counting.", False),
    ("random_shed", "Drops random items to the proxy when backlog grows. Simple counting.", False),
    ("proxy_only", "Proxy labels only. Fastest and cheapest, least accurate.", False),
]

TABS = [
    ("Overview", "Traffic arriving, LLM calls, backlog, and how the controller reacts, second by second."),
    ("Windows", "Every published result: on time or late, and its class shares. Click a bar to inspect one."),
    ("Compare", "Two runs side by side, with which one did better on each metric."),
    ("Run details", "Which data, models and settings produced the run; the evaluation figure and engine log."),
]


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    flow = "".join(
        (f'<div class="ab-arrow">→</div>' if i else "")
        + f'<div class="ab-step"><div class="n">{i + 1:02d}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for i, (t, d) in enumerate(STEPS))
    glossary = "".join(f'<div class="ab-card"><b>{k}</b><span>{v}</span></div>' for k, v in GLOSSARY)
    tabs = "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in TABS)
    policies = "".join(f'<tr class="{"hl" if hl else ""}"><td><code>{k}</code></td><td>{v}</td></tr>'
                       for k, v, hl in POLICIES)
    st.markdown(f"""
<div class="ab">
<h3>What SLOSH is</h3>
<p class="lead">SLOSH counts what a live text stream is about (for example, how many headlines are World,
Sports, Business or Science) using LLMs, and publishes those counts <b>on time even when traffic bursts
far beyond what the LLMs can handle</b>, without the counts drifting away from what the big model would
have said.</p>

<h3>The problem</h3>
<p>Large language models label text well but slowly. When a burst arrives, sending every item to the big
model builds a queue and results come out late. Dropping items at random keeps results on time but makes
the counts wrong, because the dropped items are not a fair sample. SLOSH aims for both: <b>on time</b> and
<b>accurate</b>.</p>

<h3>How it works</h3>
<div class="ab-flow">{flow}</div>
<p class="muted">The key idea: items are skipped on purpose, by known probabilities, and a random sample
is always checked by the big model. That lets SLOSH correct for what it skipped, so the published shares
stay unbiased, and it can say how sure it is (the 95% interval).</p>

<h3>What a good run looks like</h3>
<div class="ab-grid">
<div class="ab-card"><b>On time</b><span>Every window published before its deadline, including during the burst.</span></div>
<div class="ab-card"><b>Accurate</b><span>Low error against the reference model's labels, and the true share inside the 95% interval about 95% of the time.</span></div>
<div class="ab-card"><b>Cheaper</b><span>Fewer calls to the big model than sending it everything.</span></div>
</div>

<h3>What is compared</h3>
<p>Each run uses one <b>policy</b> (how items are routed) on one <b>workload</b> (a traffic pattern:
<code>steady</code>, <code>mmpp</code> bursty, <code>step</code> sustained overload, <code>flash</code>
one sudden burst). The point of comparing is to show that SLOSH stays on time and accurate where the
baselines give up one or the other.</p>
<table class="ab-t"><tr><th>policy</th><th>what it does</th></tr>{policies}</table>
<p class="muted">The clearest single comparison: <code>reference_only</code> against <code>slosh</code> on the same
<code>flash</code> burst. Two SLOSH runs against each other only show that results repeat.</p>

<h3>Reading this dashboard</h3>
<table class="ab-t"><tr><th>tab</th><th>what it shows</th></tr>{tabs}</table>

<h3>Terms used</h3>
<div class="ab-grid">{glossary}</div>

<h3>Running it</h3>
<p>From the <code>slosh-system</code> folder, with Kafka and Ollama running:</p>
</div>
""", unsafe_allow_html=True)
    st.code("python -m slosh.run --config configs/mac.yaml --set policy.name=reference_only "
            "--set workload.kind=flash --set run.name=demo_reference\n"
            "python -m slosh.run --config configs/mac.yaml --set policy.name=slosh "
            "--set workload.kind=flash --set run.name=demo_slosh\n"
            "streamlit run dashboard/app.py", language="bash")
    st.markdown('<div class="ab"><p class="muted">Each run appears in the sidebar within a few seconds. '
                "No post text is ever shown here: the engine does not keep it.</p></div>", unsafe_allow_html=True)
