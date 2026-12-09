"""The dashboard renders for a replay, a live and an AG News run, finished or in progress (R-DSH-1..3)."""
from __future__ import annotations

import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
pytest.importorskip("streamlit")


def _run(root: pathlib.Path, name: str, task: str, source: str, replay: bool, finished: bool, kind: str = "recorded"):
    d = root / name
    d.mkdir(parents=True)
    cfg = {"dataset": {"task": task, "source": source, "trace": {"eval": "bsky-eval"}},
           "policy": {"name": "slosh"}, "workload": {"kind": kind}, "window": {"length_s": 20, "deadline_s": 10},
           "models": {"tier2": {"model": "qwen2.5:0.5b", "base_url": "http://localhost:11434"},
                      "tier3": {"model": "qwen2.5:3b", "base_url": "http://localhost:11434"}}}
    (d / "run_config.json").write_text(json.dumps(cfg))
    tel = [{"ts": 1000.0 + i, "t": float(i), "arrivals": 2, "done2": 1, "done3": 1, "backlog": 0.5 * i,
            "windows_emitted": i // 20, "guards": 0, "mean_pi": 0.5, "mean_alpha": 0.1} for i in range(40)]
    (d / "telemetry.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tel))
    C = 5 if task == "bluesky_topic" else 4
    win = [{"wid": 50 + k, "start": 1000.0 + 20 * k, "end": 1020.0 + 20 * k, "latency_s": 2.0 + k, "status": "emitted",
            "guard": False, "n_items": 10, "proportions": [1.0 / C] * C, "ci_lo": [0] * C, "ci_hi": [5] * C}
           for k in range(2)]
    (d / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in win))
    if replay:
        (d / "schedule.json").write_text(json.dumps({"start_epoch": 1000.0, "label": "surge", "speed": 1.0}))
    if finished:
        (d / "run_meta.json").write_text(json.dumps({"models": {"2": "qwen2.5:0.5b", "3": "qwen2.5:3b"},
                                                     "base_urls": {"2": "http://localhost:11434",
                                                                   "3": "http://localhost:11434"},
                                                     "dataset_source": source, "trace": "bsky-eval"}))
        (d / "summary.json").write_text(json.dumps({"slo_violation_rate": 0.0, "latency_p99_s": 3.0, "tv_mean": 0.05,
                                                    "ci_coverage": 0.95, "tier3_calls_per_1k": 300.0}))


@pytest.mark.parametrize("case", ["replay", "live", "agnews", "in_progress"])
def test_dashboard_renders(tmp_path, monkeypatch, case):
    from streamlit.testing.v1 import AppTest

    root = tmp_path / "runs"
    _run(root, "other", "bluesky_topic", "trace", True, True)
    if case == "replay":
        _run(root, "target", "bluesky_topic", "trace", True, True)
    elif case == "live":
        _run(root, "target", "bluesky_topic", "trace", False, True)
    elif case == "agnews":
        _run(root, "target", "ag_news", "csv", True, True, kind="flash")
    else:
        _run(root, "target", "bluesky_topic", "trace", True, False)
    monkeypatch.setenv("SLOSH_RUNS_DIR", str(root))
    monkeypatch.setenv("SLOSH_DASHBOARD_REFRESH", "0")
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    at.sidebar.selectbox[0].set_value("target")
    at.run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "qwen2.5:3b" in text and "http://localhost:11434" in text
    assert ("live (no replayer schedule)" in text) == (case == "live")
    assert "Compare two runs" in text
    if case == "in_progress":
        assert "run in progress" in text
