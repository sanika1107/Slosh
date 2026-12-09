"""Scores finished runs against the offline reference labels (proposal Section 8.8).

    python -m slosh.evaluate runs/<run>              # one run: summary.json, window_metrics.csv, figures
    python -m slosh.evaluate runs/<experiment> --compare   # every run below a folder: results.csv + figures
    python -m slosh.evaluate runs/<run_a> --overlay runs/<run_b>   # backlog and latency of two runs

Summary keys (selection):
  item_accuracy_gt   accuracy of the final item labels against ground truth: the dataset labels
                     (AG News and other labelled datasets) or the human consensus labels of a
                     recording (only items that have one; null if none do)
  workload           the workload kind, or for recorded runs the excerpt label (e.g. surge)
  speed              effective time compression of a recorded replay (from schedule.json)
  max_send_lag_s     replay fidelity: largest delay of a send behind its schedule

With --compare, paired_tests.csv compares SLOSH with every other policy window by window (matched
on wk, the window index relative to the replay start; see slosh/stats.py). Windows are
autocorrelated and windows pooled across seeds are not independent.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import pandas as pd

from .config import resolve
from .stats import PAIRED_COLUMNS, paired_table
from .estimator import slosh_estimate, to_proportions
from .reference import load_reference
from .runlog import read_jsonl
from .tasks import get_task, load_eval_items


def _cfg(run: pathlib.Path) -> dict:
    """The run's configuration; keys added in later versions are filled from the defaults so that
    run folders written by older versions still evaluate."""
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    cfg.pop("_resolved", None)
    try:
        import yaml

        from .config import DEFAULT_CONFIG, deep_merge

        return deep_merge(yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), cfg)
    except KeyError:
        return cfg


def _tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def evaluate_run(run: pathlib.Path, plots: bool = True) -> dict:
    cfg = _cfg(run)
    task = get_task(cfg)
    C = task.n_classes
    D = float(cfg["window"]["deadline_s"])
    ref = load_reference(cfg)
    gt = {it.item_id: it.label for it in load_eval_items(cfg) if it.label >= 0}
    meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else {}
    sched = json.loads((run / "schedule.json").read_text()) if (run / "schedule.json").exists() else {}
    T = float(cfg["window"]["length_s"])
    start_epoch = sched.get("start_epoch")
    variant = (run / "variant.txt").read_text().strip() if (run / "variant.txt").exists() else None
    policy_label = variant or cfg["policy"]["name"]
    windows = read_jsonl(run / "windows.jsonl")
    items = read_jsonl(run / "items.jsonl")
    by_w: dict[int, list[dict]] = {}
    for r in items:
        by_w.setdefault(r["wid"], []).append(r)

    rows = []
    for w in sorted(windows, key=lambda x: x["wid"]):
        recs = by_w.get(w["wid"], [])
        n = len(recs)
        missed = w["status"] != "emitted"
        latency = math.inf if missed else float(w["latency_s"])
        wk = round((float(w["start"]) - float(start_epoch)) / T) if start_epoch is not None else math.nan
        row = {"wid": w["wid"], "wk": wk, "seed": cfg["run"]["seed"], "policy": policy_label, "n_items": n,
               "latency_s": latency, "missed": missed, "guard": w["guard"], "late": missed or latency > D}
        covered = n > 0 and all(r["item_id"] in ref for r in recs)
        row["covered"] = covered
        if covered and not missed:
            true_counts = np.bincount([ref[r["item_id"]] for r in recs], minlength=C).astype(float)
            p_true = true_counts / n
            p_rep = np.array(w["proportions"], dtype=float)
            p_naive = to_proportions(np.array(w["naive_counts"], dtype=float), n)
            row.update(tv=_tv(p_rep, p_true), tv_naive=_tv(p_naive, p_true),
                       top1=int(np.argmax(p_rep) == np.argmax(p_true)),
                       true_top_share=float(p_true.max()), true_top=int(np.argmax(p_true)))
            for c in range(C):
                row[f"p_true_{c}"] = float(p_true[c])
                row[f"p_est_{c}"] = float(p_rep[c])
            if w.get("ci_lo") is not None:
                lo, hi = np.array(w["ci_lo"]), np.array(w["ci_hi"])
                row["coverage"] = float(np.mean((lo <= true_counts + 1e-9) & (true_counts <= hi + 1e-9)))
                row["ci_width"] = float(np.mean((hi - lo) / n))
                for c in range(C):
                    row[f"ci_lo_{c}"] = float(lo[c] / n)
                    row[f"ci_hi_{c}"] = float(hi[c] / n)
                # the same records re-estimated offline, as a consistency check of the online estimate
                n_hat, _ = slosh_estimate(recs, C)
                row["offline_check"] = float(np.abs(n_hat - np.array(w["counts"])).max())
        rows.append(row)
    wm = pd.DataFrame(rows)
    if not wm.empty:
        wm.to_csv(run / "window_metrics.csv", index=False)

    finals = [r for r in items if r["item_id"] in gt]
    item_acc = float(np.mean([r["final"] == gt[r["item_id"]] for r in finals])) if finals else None
    with_ref = [r for r in items if r["item_id"] in ref]
    item_ref = float(np.mean([r["final"] == ref[r["item_id"]] for r in with_ref])) if with_ref else None
    online = [r for r in items if r["y"] is not None and r["item_id"] in ref]
    determinism = float(np.mean([r["y"] == ref[r["item_id"]] for r in online])) if online else None
    n_items = max(len(items), 1)
    calls = {int(k): v for k, v in meta.get("calls", {}).items()}
    busy = {int(k): v for k, v in meta.get("busy_s", {}).items()}
    lat = wm["latency_s"].replace(math.inf, np.nan) if not wm.empty else pd.Series(dtype=float)
    scored = wm[wm.get("tv").notna()] if "tv" in wm else pd.DataFrame()

    def q(x, p):
        return None if x.dropna().empty else round(float(np.nanpercentile(x, p)), 3)

    workload = cfg["workload"]["kind"]
    if workload == "recorded":
        r = cfg["workload"]["recorded"]
        end = "end" if r["end_s"] is None else f"{float(r['end_s']):g}"
        workload = r["label"] or f"recorded_{float(r['start_s']):g}-{end}"
    summary = {
        "run": run.name, "policy": policy_label, "workload": workload,
        "source": cfg["dataset"]["source"],
        "trace": cfg["dataset"]["trace"]["eval"] if cfg["dataset"]["source"] == "trace" else None,
        "speed": sched.get("speed"),
        "human_labelled_items": int(sum(r["item_id"] in gt for r in items)),
        "max_send_lag_s": sched.get("max_send_lag_s"),
        "seed": cfg["run"]["seed"], "estimator": cfg["policy"]["estimator"] if cfg["policy"]["name"] == "slosh" else "naive",
        "items": len(items), "windows": len(wm),
        "windows_scored": int(len(scored)), "windows_missing_reference": int((~wm["covered"]).sum()) if not wm.empty else 0,
        "deadline_s": D,
        "latency_p50_s": q(lat, 50), "latency_p95_s": q(lat, 95), "latency_p99_s": q(lat, 99),
        "latency_max_s": None if lat.dropna().empty else round(float(lat.max()), 3),
        "slo_violation_rate": round(float(wm["late"].mean()), 4) if not wm.empty else None,
        "never_emitted": int(wm["missed"].sum()) if not wm.empty else 0,
        "guard_rate": round(float(wm["guard"].mean()), 4) if not wm.empty else None,
        "tv_mean": round(float(scored["tv"].mean()), 4) if len(scored) else None,
        "tv_p95": round(float(scored["tv"].quantile(0.95)), 4) if len(scored) else None,
        "tv_naive_mean": round(float(scored["tv_naive"].mean()), 4) if len(scored) else None,
        "top1_agreement": round(float(scored["top1"].mean()), 4) if len(scored) else None,
        "ci_coverage": round(float(scored["coverage"].mean()), 4) if "coverage" in scored and len(scored) else None,
        "ci_width_mean": round(float(scored["ci_width"].mean()), 4) if "ci_width" in scored and len(scored) else None,
        "item_accuracy_gt": None if item_acc is None else round(item_acc, 4),
        "item_agreement_reference": None if item_ref is None else round(item_ref, 4),
        "online_reference_determinism": None if determinism is None else round(determinism, 4),
        "tier2_calls_per_1k": round(1000 * calls.get(2, 0) / n_items, 1),
        "tier3_calls_per_1k": round(1000 * calls.get(3, 0) / n_items, 1),
        "tier3_busy_s_per_1k": round(1000 * busy.get(3, 0.0) / n_items, 1),
        "late_items": meta.get("late_items"),
        "V": meta.get("V"),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    if plots:
        from .plots import plot_run, plot_stream_overview
        plot_run(run, cfg, wm)
        if cfg["workload"]["kind"] == "recorded":
            plot_stream_overview(run, cfg, sched)
    return summary


def find_runs(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p.parent for p in root.rglob("run_meta.json"))


PAIRED_METRICS = ("tv", "latency_s", "late")


def compare(root: pathlib.Path) -> pd.DataFrame:
    runs = find_runs(root)
    rows, frames = [], []
    for r in runs:
        s = evaluate_run(r, plots=False)
        rows.append(s)
        if (r / "window_metrics.csv").exists():
            wm = pd.read_csv(r / "window_metrics.csv")
            if {"wk", "seed", "policy"} <= set(wm.columns):
                wm["workload"] = s["workload"]
                frames.append(wm)
    df = pd.DataFrame(rows)
    if df.empty:
        print("no finished runs found")
        return df
    df.to_csv(root / "results.csv", index=False)
    keys = ["slo_violation_rate", "latency_p99_s", "tv_mean", "ci_coverage", "tier3_calls_per_1k"]
    agg = df.groupby(["workload", "policy"])[keys].mean(numeric_only=True).round(4)
    agg.to_csv(root / "results_by_policy.csv")
    print(agg.to_string())
    # every measure of RQ1-RQ3, mean and standard deviation over seeds (protocol Section 8.4)
    rq = [k for k in ("slo_violation_rate", "latency_p50_s", "latency_p95_s", "latency_p99_s", "guard_rate",
                      "tv_mean", "tv_p95", "top1_agreement", "tier3_calls_per_1k", "ci_coverage", "ci_width_mean",
                      "item_accuracy_gt") if k in df]
    g = df.groupby(["workload", "policy"])[rq]
    detail = g.mean(numeric_only=True).round(4).join(g.std(numeric_only=True).round(4), rsuffix="_sd")
    detail.insert(0, "runs", g.size())
    detail.to_csv(root / "results_by_policy_detail.csv")
    if frames:
        allw = pd.concat(frames, ignore_index=True)
        paired = pd.concat([paired_table(allw, m) for m in PAIRED_METRICS], ignore_index=True)
        if not paired.empty:
            paired = paired[PAIRED_COLUMNS]
            paired.to_csv(root / "paired_tests.csv", index=False)
            print("\npaired comparison of slosh with each baseline (window by window, matched on wk):")
            print(paired.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
            print("note: mean_diff = slosh - baseline with a 95% moving-block bootstrap interval; windows are "
                  "autocorrelated and windows pooled across seeds are not independent")
    from .plots import plot_compare
    plot_compare(df, root)
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate SLOSH runs against the reference labels.")
    ap.add_argument("path", help="a run folder, or a folder of runs with --compare")
    ap.add_argument("--compare", action="store_true", help="evaluate every run below PATH and compare policies")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--overlay", metavar="OTHER_RUN", default=None,
                    help="draw backlog and window latency of PATH and OTHER_RUN on shared axes")
    args = ap.parse_args(argv)
    path = resolve(args.path)
    if args.overlay:
        from .plots import plot_overlay
        other = resolve(args.overlay)
        out = path / "figures" / f"overlay_{other.name}.png"
        plot_overlay(path, other, out)
        print(json.dumps({"figure": str(out)}))
    elif args.compare:
        compare(path)
    else:
        print(json.dumps(evaluate_run(path, plots=not args.no_plots), indent=2))


if __name__ == "__main__":
    main()
