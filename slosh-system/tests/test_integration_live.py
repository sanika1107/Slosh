"""Live path through real Kafka (integration; R-CAP-5, R-CAP-6, R-LIV-1, R-LIV-2, R-LIV-4).

TEST ONLY in the sense of G1: the stream is the fake Jetstream server (invented sentences) and the
models are tests/mock_llm.py. Runs only when SLOSH_KAFKA is set.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import warnings

import pytest

from slosh.trace import Trace
from tests.fakes import FakeJetstream, ServerThread, trace_setup
from tests.test_integration_replay import mock_server, wait_for

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _sets(tmp_path, port, jet_port, name):
    kafka = os.environ["SLOSH_KAFKA"]
    return trace_setup(tmp_path) + [
        "workload.kind=recorded", f"kafka.bootstrap={kafka}", f"run.out_dir={tmp_path / 'runs'}",
        f"models.tier2.base_url=http://127.0.0.1:{port}", f"models.tier3.base_url=http://127.0.0.1:{port}",
        "window.length_s=2", "window.deadline_s=2", "policy.peak_rate_hint=20", "policy.max_drain_s=30",
        f"capture.bluesky.hosts=[ws://127.0.0.1:{jet_port}]", f"run.name={name}"]


@pytest.mark.integration
def test_live_session_with_recording_and_duration(tmp_path):
    """Fake Jetstream -> slosh.capture --publish (recording, duration) -> engine on the mock models:
    the engine receives exactly the recorded items, ends by itself after EOS, its item ids are the
    recording's ids, the recording loads, and the run can be evaluated afterwards."""
    name = f"itest-live-{int(time.time())}"
    with mock_server() as port, ServerThread(FakeJetstream(rate=20).app()) as jet:
        args = [x for s in _sets(tmp_path, port, jet.port, name) for x in ("--set", s)]
        p = subprocess.run([sys.executable, "-m", "slosh.live", *args, "--source", "bluesky", "--record", "rec-live",
                            "--duration-s", "8", "--keep-fraction", "1"], cwd=ROOT, capture_output=True, text=True,
                           timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    out = tmp_path / "runs" / name
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trace = Trace.load(tmp_path / "traces", "rec-live")
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["stopped_by_signal"] is False and meta["error"] is None         # ended by itself after EOS
    assert meta["items_received"] == len(trace.items) > 50 and meta["late_items"] == 0
    assert "peak hint" in meta["V_note"]
    items = [json.loads(x) for x in (out / "items.jsonl").read_text().splitlines()]
    assert sorted(r["item_id"] for r in items) == [it.id for it in trace.items]
    assert "--set dataset.trace.eval=rec-live --excerpt 0-" in p.stdout and f"slosh.evaluate {out}" in p.stdout
    run_cfg = json.loads((out / "run_config.json").read_text())
    assert run_cfg["dataset"]["trace"]["eval"] == "rec-live"                     # R-LIV-4
    cap_log = (out / "capture.log").read_text()
    assert "end-of-stream marker" in cap_log and "did:plc" not in cap_log
    from slosh.evaluate import evaluate_run

    s = evaluate_run(out, plots=False)
    assert s["trace"] == "rec-live" and s["items"] == len(trace.items)


@pytest.mark.integration
def test_live_stops_cleanly_on_sigint(tmp_path):
    """R-LIV-2: SIGINT stops capture, engine (and every child) within 15 seconds."""
    name = f"itest-live-int-{int(time.time())}"
    with mock_server() as port, ServerThread(FakeJetstream(rate=10).app()) as jet:
        args = [x for s in _sets(tmp_path, port, jet.port, name) for x in ("--set", s)]
        p = subprocess.Popen([sys.executable, "-m", "slosh.live", *args, "--record", "rec-int", "--keep-fraction", "1"],
                             cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = tmp_path / "runs" / name
        try:
            wait_for(lambda: (out / "capture.log").exists() and "[capture] source=" in (out / "capture.log").read_text(),
                     180, p)
            time.sleep(3)
            t0 = time.time()
            p.send_signal(signal.SIGINT)
            stdout, _ = p.communicate(timeout=30)
            elapsed = time.time() - t0
        finally:
            if p.poll() is None:
                p.kill()
    assert elapsed < 15, stdout
    pids = [int(x) for x in re.findall(r"started \(pid (\d+)", stdout)]
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["stopped_by_signal"] is True
    assert (tmp_path / "traces" / "rec-int.meta.json").exists()                  # the recording was finalised
