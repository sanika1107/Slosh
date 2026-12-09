"""End-to-end replay of a synthetic recording through real Kafka (integration; R-REP-1..3,
R-ENG-2, R-EVL, R-REF).

TEST ONLY in the sense of G1: the models are tests/mock_llm.py and the recording is synthetic.
Runs only when SLOSH_KAFKA is set, e.g. SLOSH_KAFKA=localhost:9092 python -m pytest -q -m integration tests
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import random
import socket
import subprocess
import sys
import time
import urllib.request

import pandas as pd
import pytest

from tests.fakes import trace_setup

ROOT = pathlib.Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(cond, timeout: float, proc: subprocess.Popen | None = None) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        if proc is not None and proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise AssertionError(f"process exited early ({proc.returncode}):\n{out}")
        time.sleep(0.3)
    raise AssertionError("timed out")


@contextlib.contextmanager
def mock_server(**opts):
    """The TEST-ONLY model stand-in on a free port."""
    port = free_port()
    args = [sys.executable, "tests/mock_llm.py", "--port", str(port), "--csv", ""]
    for k, v in opts.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    p = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def up():
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=1)
            return True
        except OSError:
            return False

    try:
        wait_for(up, 30, p)
        yield port
    finally:
        p.terminate()
        p.wait(10)


def _sets(tmp_path, port, offsets, *extra):
    kafka = os.environ["SLOSH_KAFKA"]
    return trace_setup(tmp_path, eval_offsets=offsets) + [
        "workload.kind=recorded", "workload.rate_unit=items_per_s", f"kafka.bootstrap={kafka}",
        f"run.out_dir={tmp_path / 'runs'}", f"models.tier2.base_url=http://127.0.0.1:{port}",
        f"models.tier3.base_url=http://127.0.0.1:{port}", "models.tier3.concurrency=4", *extra]


@pytest.mark.integration
def test_recorded_replay_end_to_end(tmp_path):
    """150 recorded items over 60 s, window 5 s, deadline 3 s: slosh.run completes; start_epoch
    lies on a window boundary; max_send_lag_s < 0.25; every window holds the recorded items of its
    offset range (+-2 at the edges); summary.json and window_metrics.csv carry wk; no late items."""
    rng = random.Random(4)
    offsets = sorted([0.0] + [rng.uniform(0, 60) for _ in range(149)])
    name = f"itest-replay-{int(time.time())}"
    with mock_server() as port:
        sets = _sets(tmp_path, port, offsets, "window.length_s=5", "window.deadline_s=3", "policy.max_drain_s=60",
                     "workload.recorded.label=surge")
        args = [a for s in sets for a in ("--set", s)]
        ref = subprocess.run([sys.executable, "-m", "slosh.reference", *args], cwd=ROOT, capture_output=True,
                             text=True, timeout=300)
        assert ref.returncode == 0, ref.stdout + ref.stderr
        run = subprocess.run([sys.executable, "-m", "slosh.run", *args, "--set", f"run.name={name}"], cwd=ROOT,
                             capture_output=True, text=True, timeout=400)
        assert run.returncode == 0, run.stdout + run.stderr
    out = tmp_path / "runs" / name
    sched = json.loads((out / "schedule.json").read_text())
    assert sched["start_epoch"] % 5 == 0
    assert sched["max_send_lag_s"] < 0.25
    assert sched["trace"] == "evalA" and sched["speed"] == 1.0 and sched["n_items"] == 150
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["late_items"] == 0 and meta["items_received"] == 150
    assert meta["dataset_source"] == "trace" and meta["workload_kind"] == "recorded" and meta["trace"] == "evalA"
    assert meta["base_urls"]["3"] == f"http://127.0.0.1:{port}"
    windows = [json.loads(x) for x in (out / "windows.jsonl").read_text().splitlines()]
    assert sum(w["n_items"] for w in windows) == 150
    for w in windows:
        wk = round((w["start"] - sched["start_epoch"]) / 5)
        expected = sum(1 for o in offsets if wk * 5 <= o < wk * 5 + 5)
        assert abs(w["n_items"] - expected) <= 2, (wk, w["n_items"], expected)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["workload"] == "surge" and summary["source"] == "trace" and summary["trace"] == "evalA"
    assert summary["max_send_lag_s"] == sched["max_send_lag_s"] and summary["windows_missing_reference"] == 0
    wm = pd.read_csv(out / "window_metrics.csv")
    assert {"wk", "seed", "policy"} <= set(wm.columns) and wm["wk"].notna().all()
    assert (out / "figures" / "stream_overview.png").exists()


@pytest.mark.integration
def test_calibrate_on_trace_pool_reports_null_accuracies(tmp_path):
    """R-CAL-1 (integration, test-only models): calibration works on a recording without human labels;
    throughput and ref_capacity are measured, accuracies against ground truth are null."""
    with mock_server() as port:
        sets = _sets(tmp_path, port, [i * 0.5 for i in range(400)])
        args = [a for s in sets for a in ("--set", s)]
        p = subprocess.run([sys.executable, "-m", "slosh.calibrate", *args], cwd=ROOT, capture_output=True,
                           text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    calib = json.loads(next((tmp_path / "cache").glob("calibration_bluesky_topic_*.json")).read_text())
    assert calib["proxy_accuracy"] is None and calib["tier2"]["accuracy"] is None and calib["tier3"]["accuracy"] is None
    assert calib["ref_capacity"] > 0 and 0 <= calib["tier2_tier3_agreement"] <= 1
    assert "Human labels are needed" in p.stdout
