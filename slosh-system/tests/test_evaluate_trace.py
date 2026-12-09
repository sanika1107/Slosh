"""Evaluation of recorded runs (R-EVL-1..4, R-EVL-5 figure) on synthetic finished run folders."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from slosh.config import load_config
from slosh.evaluate import compare, evaluate_run
from tests.fakes import trace_setup

T = 5.0
START = 1_800_000_000.0           # a multiple of T: the replay start (start_epoch)


def _setup(tmp_path):
    sets = trace_setup(tmp_path, n_eval=40, eval_offsets=[i * 0.5 for i in range(40)]) + [
        "workload.kind=recorded", "workload.recorded.label=surge", f"window.length_s={T}", "window.deadline_s=3"]
    cfg = load_config([], sets)
    cache = pathlib.Path(cfg["dataset"]["cache_dir"])
    with open(cache / "reference_bluesky_topic_qwen2-5-3b_evala.jsonl", "w") as fh:
        for i in range(40):
            fh.write(json.dumps({"item_id": i, "y": i % 5, "conf": 0.9, "ok": True}) + "\n")
    with open(tmp_path / "traces" / "evalA.human.jsonl", "w") as fh:
        for i in range(10):                              # humans agree with the reference on 8 of 10
            fh.write(json.dumps({"id": i, "label": i % 5 if i < 8 else (i + 1) % 5, "source": "agreed"}) + "\n")
    return cfg


def _run(root: pathlib.Path, cfg: dict, name: str, policy: str, seed: int, correct: bool, latency: float):
    d = root / name
    d.mkdir(parents=True)
    c = json.loads(json.dumps(cfg))
    c["policy"]["name"], c["run"]["seed"] = policy, seed
    (d / "run_config.json").write_text(json.dumps({**c, "_resolved": {"run": name}}))
    (d / "schedule.json").write_text(json.dumps({"kind": "recorded", "start_epoch": START, "speed": 1.0,
                                                 "max_send_lag_s": 0.012, "trace": "evalA", "label": "surge",
                                                 "segments": [[0, 10, 1.0, "recorded"]], "ref_capacity": 2.0,
                                                 "duration_s": 20.0}))
    items, windows = [], []
    for wk in range(4):
        start = START + wk * T
        wid = int(start // T)
        ids = [i for i in range(40) if wk * T <= i * 0.5 < (wk + 1) * T]
        recs = []
        for i in ids:
            h1 = i % 5 if correct else (i + 2) % 5
            recs.append({"seq": i, "item_id": i, "wid": wid, "h1": h1, "g1": 0.9, "z": 0, "route": "proxy", "R": False,
                         "pi": 1.0, "alpha": 0.0, "K_sel": False, "K_done": False, "deferred": False, "h2": None,
                         "g2": None, "hhat": None, "y": None, "A_sel": False, "A_done": False, "final": h1})
        items += recs
        counts = np.bincount([r["h1"] for r in recs], minlength=5).astype(float)
        windows.append({"wid": wid, "start": start, "end": start + T, "deadline": start + T + 3,
                        "emit_ts": start + T + latency, "latency_s": latency, "status": "emitted", "guard": False,
                        "policy": policy, "estimator": "naive", "n_kept": 0, "n_kept_done": 0, "n_audit": 0,
                        "n_audit_done": 0, "n_items": len(recs), "counts": counts.tolist(),
                        "naive_counts": counts.tolist(), "proportions": (counts / len(recs)).tolist(),
                        "ci_lo": counts.tolist(), "ci_hi": counts.tolist()})
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    (d / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows))
    (d / "telemetry.jsonl").write_text(json.dumps({"ts": START + 1, "t": 1.0, "arrivals": 2, "done2": 0, "done3": 0,
                                                   "backlog": 0.0, "windows_emitted": 0, "guards": 0}) + "\n")
    (d / "run_meta.json").write_text(json.dumps({"calls": {"2": 0, "3": 0}, "busy_s": {"2": 0, "3": 0},
                                                 "late_items": 0, "V": 0.5}))
    return d


def test_summary_and_window_metrics(tmp_path):
    """R-EVL-1, R-EVL-2, R-EVL-3, R-EVL-5."""
    cfg = _setup(tmp_path)
    run = _run(tmp_path / "runs", cfg, "surge_slosh_s1", "slosh", 1, correct=True, latency=1.0)
    s = evaluate_run(run)
    assert s["workload"] == "surge" and s["source"] == "trace" and s["trace"] == "evalA"
    assert s["speed"] == 1.0 and s["max_send_lag_s"] == 0.012
    assert s["human_labelled_items"] == 10                     # label -1 items are not ground truth
    assert s["item_accuracy_gt"] == pytest.approx(0.8)          # against the human consensus only
    assert s["item_agreement_reference"] == pytest.approx(1.0)
    assert s["tv_mean"] == pytest.approx(0.0) and s["windows_missing_reference"] == 0
    wm = pd.read_csv(run / "window_metrics.csv")
    assert list(wm["wk"]) == [0, 1, 2, 3]
    assert set(wm["seed"]) == {1} and set(wm["policy"]) == {"slosh"}
    assert (run / "figures" / "stream_overview.png").exists() and (run / "figures" / "run_overview.png").exists()


def test_default_workload_label_and_missing_schedule(tmp_path):
    """R-EVL-2: recorded_<start>-<end> without a label; R-EVL-3 / R-LIV-4: wk is NaN without schedule.json."""
    cfg = _setup(tmp_path)
    cfg["workload"]["recorded"].update({"label": None, "start_s": 0.0, "end_s": 20.0})
    run = _run(tmp_path / "runs", cfg, "live", "slosh", 1, correct=True, latency=1.0)
    (run / "schedule.json").unlink()
    s = evaluate_run(run, plots=False)
    assert s["workload"] == "recorded_0-20" and s["speed"] is None
    assert pd.read_csv(run / "window_metrics.csv")["wk"].isna().all()


def test_compare_writes_paired_tests(tmp_path):
    """R-EVL-4: results.csv, results_by_policy.csv and paired_tests.csv (SLOSH vs each baseline)."""
    cfg = _setup(tmp_path)
    root = tmp_path / "runs" / "exp"
    for seed in (1, 2, 3):
        _run(root, cfg, f"surge_slosh_s{seed}", "slosh", seed, correct=True, latency=1.0 + 0.1 * seed)
    _run(root, cfg, "surge_reference_only_s1", "reference_only", 1, correct=False, latency=6.0)
    df = compare(root)
    assert len(df) == 4
    assert (root / "results.csv").exists() and (root / "results_by_policy.csv").exists()
    by = pd.read_csv(root / "results_by_policy.csv")
    assert set(by["workload"]) == {"surge"} and set(by["policy"]) == {"slosh", "reference_only"}
    p = pd.read_csv(root / "paired_tests.csv")
    assert list(p.columns) == ["workload", "baseline", "metric", "n_pairs", "mean_slosh", "mean_baseline",
                               "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p"]
    assert set(p["metric"]) == {"tv", "latency_s", "late"} and set(p["baseline"]) == {"reference_only"}
    lat = p[p["metric"] == "latency_s"].iloc[0]
    assert lat["n_pairs"] == 12 and lat["mean_diff"] == pytest.approx(1.2 - 6.0)
    late = p[p["metric"] == "late"].iloc[0]
    assert late["mean_diff"] == pytest.approx(-1.0)
    assert (root / "figures" / "pareto.png").exists()


def test_overlay_figure(tmp_path):
    """R-EVL-5 (SHOULD): backlog and latency of two runs on shared axes."""
    from slosh.plots import plot_overlay

    cfg = _setup(tmp_path)
    a = _run(tmp_path / "runs", cfg, "acc_ref", "reference_only", 1, correct=False, latency=6.0)
    b = _run(tmp_path / "runs", cfg, "acc_slosh", "slosh", 1, correct=True, latency=1.0)
    out = a / "figures" / "overlay.png"
    plot_overlay(a, b, out)
    assert out.exists() and out.stat().st_size > 1000
