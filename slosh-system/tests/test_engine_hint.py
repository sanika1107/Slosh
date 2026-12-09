"""The engine's only logic change: policy.peak_rate_hint (R-ENG-1, R-ENG-3)."""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

from slosh.config import load_config
from slosh.controller import auto_V
from tests.fakes import trace_setup

ROOT = pathlib.Path(__file__).resolve().parent.parent


def make_engine(tmp_path, *extra):
    from slosh.engine import Engine

    cfg = load_config([], trace_setup(tmp_path) + ["workload.kind=recorded", *extra])
    out = tmp_path / "run"
    out.mkdir()
    return Engine(cfg, "hint-test", out, "slosh-in-hint-test")


def test_hint_sets_V_without_building_a_schedule(tmp_path, monkeypatch):
    """R-ENG-1: with peak_rate_hint, V = auto_V(0.25 * slack, hint, s2, s3) and no schedule is built."""
    import slosh.engine as engine_mod

    def boom(*a, **k):
        raise AssertionError("build_schedule must not be called when policy.peak_rate_hint is set")

    monkeypatch.setattr(engine_mod, "build_schedule", boom)
    eng = make_engine(tmp_path, "policy.peak_rate_hint=6.0")
    s2 = float(eng.calib.get("tier2", {}).get("work_s", 0.2))
    s3 = float(eng.calib.get("tier3", {}).get("work_s", 1.0))
    assert eng.V == pytest.approx(auto_V(0.25 * eng.slack, 6.0, s2, s3))
    assert eng.V_note == "auto (peak hint 6.00 items/s)"


def test_configured_V_and_schedule_path_unchanged(tmp_path):
    """Without the hint the engine derives V from the schedule's peak rate, as before."""
    eng = make_engine(tmp_path)
    assert eng.V_note.startswith("auto (peak ")
    eng2 = make_engine(tmp_path / "b", "policy.V=0.25")
    assert eng2.V == 0.25 and eng2.V_note == "configured"


def test_fallback_warning_when_no_schedule(tmp_path, monkeypatch, capsys):
    """R-ENG-3: without the hint and with an unbuildable schedule, V falls back to 0.5 with a warning
    that suggests policy.peak_rate_hint."""
    import slosh.engine as engine_mod

    def fail(*a, **k):
        raise RuntimeError("no schedule here")

    monkeypatch.setattr(engine_mod, "build_schedule", fail)
    eng = make_engine(tmp_path)
    assert eng.V == 0.5 and eng.V_note.startswith("fallback 0.5")
    out = capsys.readouterr().out
    assert "WARNING" in out and "policy.peak_rate_hint" in out


@pytest.mark.integration
def test_engine_without_replayer_runs_until_signal(tmp_path):
    """R-ENG-3 (integration, test-only model server): an engine without a replayer keeps running
    until SIGINT, then writes run_meta.json with stopped_by_signal true; item_id -1 items are
    processed in windows without breaking them."""
    from tests.test_integration_replay import mock_server, wait_for

    kafka = os.environ["SLOSH_KAFKA"]
    with mock_server() as port:
        sets = trace_setup(tmp_path) + [
            "workload.kind=recorded", f"kafka.bootstrap={kafka}", f"run.out_dir={tmp_path / 'runs'}",
            f"models.tier2.base_url=http://127.0.0.1:{port}", f"models.tier3.base_url=http://127.0.0.1:{port}",
            "window.length_s=2", "window.deadline_s=2", "policy.peak_rate_hint=5", "run.name=nohint-signal"]
        args = [a for s in sets for a in ("--set", s)]
        run = tmp_path / "runs" / "nohint-signal"
        eng = subprocess.Popen([sys.executable, "-m", "slosh.engine", *args], cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            wait_for(lambda: (run / "ready").exists(), 120, eng)
            send = subprocess.run([sys.executable, "-m", "slosh.send", *args, "--run", "nohint-signal",
                                   "The team won the final match", "A new phone was launched today"],
                                  cwd=ROOT, capture_output=True, text=True, timeout=60)
            assert send.returncode == 0, send.stderr
            wait_for(lambda: (run / "windows.jsonl").exists() and (run / "windows.jsonl").read_text().strip(), 30, eng)
            time.sleep(3)
            assert eng.poll() is None                        # still running without a replayer
            eng.send_signal(signal.SIGINT)
            out, _ = eng.communicate(timeout=30)
        finally:
            if eng.poll() is None:
                eng.kill()
        meta = json.loads((run / "run_meta.json").read_text())
        assert meta["stopped_by_signal"] is True and meta["error"] is None
        assert meta["items_received"] == 2
        items = [json.loads(x) for x in (run / "items.jsonl").read_text().splitlines()]
        assert all(r["item_id"] == -1 for r in items) and len(items) == 2
