"""Figures for single runs and for policy comparisons."""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .runlog import read_jsonl  # noqa: E402

import json  # noqa: E402

INK, ACCENT, MUTED, WARN = "#1f2328", "#1f5f9e", "#8b949e", "#c4532d"
POLICY_ORDER = ["slosh", "reference_only", "static_cascade", "ocl_style", "load_adaptive", "random_shed", "proxy_only"]
POLICY_COLORS = {"slosh": "#1f5f9e", "reference_only": "#6e7781", "static_cascade": "#9a6700",
                 "ocl_style": "#bf8700", "load_adaptive": "#8250df", "random_shed": "#c4532d",
                 "proxy_only": "#afb8c1"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e8eb", linewidth=0.8)
    ax.tick_params(colors=INK, labelsize=8)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9ced6")


def plot_run(run: pathlib.Path, cfg: dict, wm: pd.DataFrame) -> None:
    out = run / "figures"
    out.mkdir(exist_ok=True)
    tel = pd.DataFrame(read_jsonl(run / "telemetry.jsonl"))
    D = float(cfg["window"]["deadline_s"])
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=False)
    fig.suptitle(f"{run.name}", fontsize=10, color=INK, x=0.02, ha="left")

    ax = axes[0]
    if not tel.empty:
        sm = lambda s: s.rolling(5, min_periods=1).mean()  # noqa: E731
        ax.plot(tel["t"], sm(tel["arrivals"]), color=INK, lw=1.2, label="arrivals / s")
        ax.plot(tel["t"], sm(tel["done3"]), color=ACCENT, lw=1.0, label="reference calls / s")
        ax.plot(tel["t"], sm(tel["done2"]), color=MUTED, lw=1.0, label="small-LLM calls / s")
    ax.set_title("Load (5 s moving average)", fontsize=9, loc="left", color=INK)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    _style(ax)

    ax = axes[1]
    if not tel.empty:
        ax.plot(tel["t"], tel["backlog"], color=INK, lw=1.2, label="LLM backlog (s of work)")
        if "mean_pi" in tel:
            ax2 = ax.twinx()
            ax2.plot(tel["t"], tel["mean_pi"], color=ACCENT, lw=1.0, label="mean keep probability")
            ax2.plot(tel["t"], tel["mean_alpha"], color=ACCENT, lw=1.0, ls="--", label="mean audit rate")
            ax2.set_ylim(0, 1.05)
            ax2.tick_params(labelsize=8)
            ax2.legend(fontsize=7, frameon=False, loc="upper right")
        if "drop_prob" in tel:
            ax2 = ax.twinx()
            ax2.plot(tel["t"], tel["drop_prob"], color=WARN, lw=1.0, label="shed probability")
            ax2.set_ylim(0, 1.05)
            ax2.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("Backlog and control decisions", fontsize=9, loc="left", color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    _style(ax)

    ax = axes[2]
    if not wm.empty:
        lat = wm["latency_s"].replace(np.inf, np.nan)
        x = np.arange(len(wm))
        ax.bar(x, lat, color=[WARN if l else ACCENT for l in wm["late"]], width=0.8)
        ax.axhline(D, color=INK, lw=0.8, ls="--")
        ax.text(len(wm) - 0.5, D, " deadline", fontsize=7, va="bottom", ha="right", color=INK)
        ax.set_xlabel("window", fontsize=8)
    ax.set_title("Window result latency after the window closes (s)", fontsize=9, loc="left", color=INK)
    _style(ax)

    ax = axes[3]
    if not wm.empty and "tv" in wm:
        scored = wm.dropna(subset=["tv"])
        if not scored.empty:
            c = int(pd.Series(scored["true_top"]).mode()[0])
            x = scored.index.to_numpy()
            ax.plot(x, scored[f"p_true_{c}"], color=INK, lw=1.2, marker="o", ms=3, label="reference share")
            ax.plot(x, scored[f"p_est_{c}"], color=ACCENT, lw=1.0, marker="o", ms=3, label="reported share")
            if f"ci_lo_{c}" in scored:
                ax.fill_between(x, scored[f"ci_lo_{c}"], scored[f"ci_hi_{c}"], color=ACCENT, alpha=0.15,
                                lw=0, label="95% interval")
            from .tasks import get_task
            name = get_task(cfg).labels[c]
            ax.set_title(f"Share of '{name}' per window: reported vs reference", fontsize=9, loc="left", color=INK)
            ax.legend(fontsize=7, frameon=False, ncol=3)
            ax.set_xlabel("window", fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "run_overview.png", dpi=150)
    plt.close(fig)


def plot_compare(df: pd.DataFrame, root: pathlib.Path) -> None:
    out = root / "figures"
    out.mkdir(exist_ok=True)
    metrics = [("slo_violation_rate", "Late or missing window results (fraction)"),
               ("latency_p99_s", "p99 window latency (s)"),
               ("tv_mean", "Mean total-variation error vs reference"),
               ("tier3_calls_per_1k", "Reference-model calls per 1,000 items")]
    workloads = list(dict.fromkeys(df["workload"]))
    policies = [p for p in POLICY_ORDER if p in set(df["policy"])] + sorted(set(df["policy"]) - set(POLICY_ORDER))
    agg = df.groupby(["workload", "policy"]).mean(numeric_only=True)
    err = df.groupby(["workload", "policy"]).std(numeric_only=True)
    fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 2.6 * len(metrics)))
    width = 0.8 / max(len(policies), 1)
    for ax, (m, title) in zip(np.atleast_1d(axes), metrics):
        for j, pol in enumerate(policies):
            vals = [agg[m].get((w, pol), np.nan) for w in workloads]
            errs = [err[m].get((w, pol), 0.0) if (w, pol) in err.index else 0.0 for w in workloads]
            xs = np.arange(len(workloads)) + j * width - 0.4 + width / 2
            ax.bar(xs, vals, width=width * 0.92, color=POLICY_COLORS.get(pol, MUTED), label=pol,
                   yerr=np.nan_to_num(errs), error_kw={"lw": 0.6, "capsize": 1.5})
        ax.set_xticks(np.arange(len(workloads)))
        ax.set_xticklabels(workloads, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        _style(ax)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    plot_pareto(df, root)
    plot_coverage(df, root)


def plot_pareto(df: pd.DataFrame, root: pathlib.Path) -> None:
    """Cost (reference calls per 1,000 items) against mean total-variation error, per workload."""
    if "tv_mean" not in df or df["tv_mean"].dropna().empty:
        return
    out = root / "figures"
    out.mkdir(exist_ok=True)
    workloads = list(dict.fromkeys(df["workload"]))
    agg = df.groupby(["workload", "policy"])[["tier3_calls_per_1k", "tv_mean"]].mean()
    fig, axes = plt.subplots(1, len(workloads), figsize=(4.2 * len(workloads), 3.6), squeeze=False)
    for ax, w in zip(axes[0], workloads):
        sub = agg.loc[w] if w in agg.index.get_level_values(0) else pd.DataFrame()
        for pol, r in sub.iterrows():
            if np.isnan(r["tv_mean"]):
                continue
            ax.scatter(r["tier3_calls_per_1k"], r["tv_mean"], color=POLICY_COLORS.get(pol, MUTED), s=28, zorder=3)
            ax.annotate(pol, (r["tier3_calls_per_1k"], r["tv_mean"]), fontsize=6, xytext=(3, 3),
                        textcoords="offset points", color=INK)
        ax.set_title(str(w), fontsize=9, loc="left", color=INK)
        ax.set_xlabel("reference calls per 1,000 items", fontsize=8)
        ax.set_ylabel("mean TV error vs reference", fontsize=8)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=150)
    plt.close(fig)


def plot_coverage(df: pd.DataFrame, root: pathlib.Path) -> None:
    """Interval coverage by workload (excerpt) and policy, against the nominal 95%."""
    if "ci_coverage" not in df or df["ci_coverage"].dropna().empty:
        return
    out = root / "figures"
    out.mkdir(exist_ok=True)
    sub = df.dropna(subset=["ci_coverage"])
    workloads = list(dict.fromkeys(sub["workload"]))
    policies = [p for p in POLICY_ORDER if p in set(sub["policy"])] + \
        sorted(set(sub["policy"]) - set(POLICY_ORDER))
    agg = sub.groupby(["workload", "policy"])["ci_coverage"].mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    width = 0.8 / max(len(policies), 1)
    for j, pol in enumerate(policies):
        vals = [agg.get((w, pol), np.nan) for w in workloads]
        ax.bar(np.arange(len(workloads)) + j * width - 0.4 + width / 2, vals, width=width * 0.92,
               color=POLICY_COLORS.get(pol, MUTED), label=pol)
    ax.axhline(0.95, color=INK, lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(workloads)))
    ax.set_xticklabels(workloads, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Coverage of the reported 95% intervals", fontsize=9, loc="left", color=INK)
    ax.legend(fontsize=7, frameon=False, ncol=4)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "coverage.png", dpi=150)
    plt.close(fig)


def plot_stream_overview(run: pathlib.Path, cfg: dict, sched_info: dict) -> None:
    """Arrivals per second of the replayed schedule against the measured reference capacity
    (R-EVL-5), so a reader sees where the stream exceeds what the reference model can serve."""
    out = run / "figures"
    out.mkdir(exist_ok=True)
    ref_cap = sched_info.get("ref_capacity")
    times = None
    try:
        from .tasks import load_eval_items
        from .workloads import build_schedule

        times = build_schedule(cfg, load_eval_items(cfg), ref_cap, int(cfg["run"]["seed"])).times
    except Exception:  # noqa: BLE001 - fall back to the 10-second segments in schedule.json
        times = None
    fig, ax = plt.subplots(figsize=(9, 3.2))
    if times is not None and len(times):
        dur = float(sched_info.get("duration_s") or times.max())
        per_s = np.bincount(np.minimum(times.astype(int), int(dur)), minlength=int(dur) + 1)[: int(np.ceil(dur)) or 1]
        ax.bar(np.arange(len(per_s)), per_s, width=1.0, color="#c9d6e8", label="arrivals per second")
    segs = sched_info.get("segments") or []
    if segs:
        xs = [x for s in segs for x in (s[0], s[1])]
        ys = [s[2] for s in segs for _ in (0, 1)]
        ax.plot(xs, ys, color=ACCENT, lw=1.2, label="10-second mean rate")
    if ref_cap:
        ax.axhline(float(ref_cap), color=WARN, lw=1.0, ls="--")
        ax.text(ax.get_xlim()[1], float(ref_cap), " reference capacity", fontsize=7, va="bottom", ha="right",
                color=WARN)
    speed = sched_info.get("speed")
    note = f" (time-compressed x{speed:.3g})" if speed and abs(float(speed) - 1.0) > 1e-9 else ""
    ax.set_title(f"{run.name}: replayed stream {sched_info.get('label', '')}{note}", fontsize=9, loc="left",
                 color=INK)
    ax.set_xlabel("seconds since replay start", fontsize=8)
    ax.set_ylabel("items / s", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "stream_overview.png", dpi=150)
    plt.close(fig)


def _aligned(run: pathlib.Path):
    """Telemetry and windows of a run on a shared clock: seconds since the replay start when the
    run has a schedule.json, else seconds since the engine became ready."""
    tel = pd.DataFrame(read_jsonl(run / "telemetry.jsonl"))
    win = pd.DataFrame(read_jsonl(run / "windows.jsonl"))
    sched_p = run / "schedule.json"
    start = json.loads(sched_p.read_text()).get("start_epoch") if sched_p.exists() else None
    if not tel.empty:
        tel["x"] = tel["ts"] - start if start is not None else tel["t"]
    if not win.empty:
        win["x"] = (win["end"] - start) if start is not None else (win["end"] - win["end"].min())
        win["latency"] = pd.to_numeric(win["latency_s"], errors="coerce")
    return tel, win


def plot_overlay(run_a: pathlib.Path, run_b: pathlib.Path, out: pathlib.Path) -> None:
    """Backlog and window latency of two runs on shared axes (e.g. reference-only vs SLOSH)."""
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_p = run_a / "run_config.json"
    D = float(json.loads(cfg_p.read_text())["window"]["deadline_s"]) if cfg_p.exists() else None
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for run, color in ((run_a, MUTED), (run_b, ACCENT)):
        tel, win = _aligned(run)
        name = (run / "variant.txt").read_text().strip() if (run / "variant.txt").exists() else run.name
        if not tel.empty:
            axes[0].plot(tel["x"], tel["backlog"], color=color, lw=1.2, label=name)
        if not win.empty:
            axes[1].plot(win["x"], win["latency"], color=color, lw=1.0, marker="o", ms=3, label=name)
    axes[0].set_title("LLM backlog (seconds of work)", fontsize=9, loc="left", color=INK)
    axes[1].set_title("Window result latency after the window closes (s)", fontsize=9, loc="left", color=INK)
    if D is not None:
        axes[1].axhline(D, color=INK, lw=0.8, ls="--")
        axes[1].text(axes[1].get_xlim()[1], D, " deadline", fontsize=7, va="bottom", ha="right", color=INK)
    axes[1].set_xlabel("seconds since replay start", fontsize=8)
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
