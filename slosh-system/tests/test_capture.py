"""Capture tool against the fake Jetstream server (R-CAP-1..4, R-CAP-7..11, R-DATA-1..4)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pathlib
import resource
import signal
import subprocess
import sys
import time
import warnings

import pytest

from slosh.capture import Capture, CaptureError, RecordSink
from slosh.config import load_config
from slosh.trace import Trace
from tests.fakes import FakeJetstream, ServerThread, start_app

ROOT = pathlib.Path(__file__).resolve().parent.parent
UA = "slosh-test/9 (contact: private-test-value)"


def cfg_for(tmp: pathlib.Path, port: int, **extra) -> dict:
    sets = [f"capture.bluesky.hosts=[ws://127.0.0.1:{port}]", f"dataset.trace.dir={tmp}", "capture.min_chars=5",
            "capture.min_words=2", f'capture.user_agent="{UA}"', "capture.first_event_timeout_s=10"]
    sets += [f"{k}={v}" for k, v in extra.items()]
    return load_config([], sets, check_files=False)


def run_capture(cfg, **kw):
    lines: list[str] = []

    async def main():
        fake = FakeJetstream(rate=kw.pop("rate", 100), mix=kw.pop("mix", True))
        runner, port = await start_app(fake.app())
        try:
            cfg["capture"]["bluesky"]["hosts"] = [f"ws://127.0.0.1:{port}"]
            cap = Capture(cfg, out=lines.append, **kw)
            code = await cap.run()
            return code, cap, fake
        finally:
            await runner.cleanup()

    code, cap, fake = asyncio.run(main())
    return code, cap, fake, lines


def test_record_trace_and_meta(tmp_path):
    """R-CAP-4, R-DATA-1, R-DATA-4, R-CAP-11: consecutive ids, non-decreasing ts, exact fields,
    counters invariant, file_sha256, user agent sent but never stored."""
    cfg = cfg_for(tmp_path, 1, **{"capture.name": "t1", "capture.keep_fraction": 0.7, "capture.duration_s": 2.5})
    code, cap, fake, lines = run_capture(cfg)
    assert code == 0
    raw = (tmp_path / "t1.jsonl").read_bytes()
    recs = [json.loads(x) for x in raw.decode().splitlines()]
    assert len(recs) > 20
    assert [r["id"] for r in recs] == list(range(len(recs)))
    assert all(b["ts"] >= a["ts"] for a, b in zip(recs, recs[1:]))
    assert all(set(r) == {"id", "ts", "src_ts", "text", "lang", "src"} for r in recs)
    assert all(r["src"] == "bluesky" and r["lang"] in ("en", "en-US") for r in recs)
    meta = json.loads((tmp_path / "t1.meta.json").read_text())
    assert not (tmp_path / "t1.meta.json.partial").exists()
    c = meta["counts"]
    assert c["seen"] == c["kept"] + sum(c["dropped"].values()) and c["kept"] == len(recs)
    assert c["dropped"]["not_post"] > 0 and c["dropped"]["lang"] > 0 and c["dropped"]["sampled_out"] > 0
    assert meta["file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert meta["sampler"] == {"kind": "blake2b-64", "keep_fraction": 0.7}
    assert meta["user_agent_set"] is True and meta["task_hint"] == "bluesky_topic"
    assert fake.connections[0]["headers"]["User-Agent"] == UA
    everything = raw.decode() + json.dumps(meta) + "\n".join(lines)
    assert UA not in everything and "private-test-value" not in everything
    assert "did:plc" not in everything                          # R-DATA-2: no author identifiers
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = Trace.load(tmp_path, "t1")                             # loads without any warning
    assert len(t.items) == len(recs)


def test_ts_never_decreases_when_clock_steps_back(tmp_path):
    """R-CAP-4, edge case 'clock steps': ts = max(previous, clock)."""
    sink = RecordSink(tmp_path, "clock", "bluesky")
    times = [100.0, 101.5, 99.0, 99.5, 102.25, 50.0, 103.0]
    out = [sink.write(t, None, f"text number {i}", "en") for i, t in enumerate(times)]
    sink.close()
    ts = [t for _, t in out]
    assert ts == [100.0, 101.5, 101.5, 101.5, 102.25, 102.25, 103.0]
    assert [i for i, _ in out] == list(range(len(times)))


def test_refuses_to_overwrite(tmp_path):
    """R-CAP-2: an existing trace is never overwritten without --overwrite."""
    RecordSink(tmp_path, "same", "bluesky").close()
    with pytest.raises(CaptureError, match="--overwrite"):
        RecordSink(tmp_path, "same", "bluesky")
    RecordSink(tmp_path, "same", "bluesky", overwrite=True).close()


def test_validation_messages(tmp_path):
    """R-CAP-2: missing keep_fraction points to --probe; a record sink needs --name; a sink is required."""
    cfg = cfg_for(tmp_path, 1, **{"capture.name": "x"})
    with pytest.raises(CaptureError, match="--probe"):
        Capture(cfg).validate()
    cfg = cfg_for(tmp_path, 1, **{"capture.keep_fraction": 0.1})
    with pytest.raises(CaptureError, match="--name"):
        Capture(cfg).validate()
    with pytest.raises(CaptureError, match="nothing to do"):
        Capture(cfg, record=False).validate()
    Capture(cfg, probe_s=5).validate()                 # probing needs neither


def test_probe_suggests_fraction(tmp_path):
    """R-CAP-7: probe disables sampling, stores nothing and suggests min(1, R / passed_per_s)."""
    cfg = cfg_for(tmp_path, 1)
    code, cap, _, lines = run_capture(cfg, probe_s=2.0, target_rate=3.0, rate=200)
    assert code == 0
    r = cap.probe_result
    assert r["passed_per_s"] > 3.0 and cap.counters.dropped["sampled_out"] == 0
    assert r["suggested_keep_fraction"] == float(f"{min(1.0, 3.0 / r['passed_per_s']):.3g}")
    assert any(f"suggested keep_fraction = {r['suggested_keep_fraction']:.3g}" in x for x in lines)
    assert not list(tmp_path.glob("*.jsonl"))


def _cli(tmp_path, port, *args, **env):
    cmd = [sys.executable, "-m", "slosh.capture", "--source", "bluesky",
           "--set", f"capture.bluesky.hosts=[ws://127.0.0.1:{port}]", "--set", f"dataset.trace.dir={tmp_path}",
           "--set", "capture.min_chars=5", "--set", "capture.min_words=2", *args]
    return subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env={**os.environ, **env})


def _wait_lines(path: pathlib.Path, n: int, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if path.exists() and path.read_bytes().count(b"\n") >= n:
            return
        time.sleep(0.2)
    raise AssertionError(f"{path} did not reach {n} lines")


def test_kill_9_leaves_loadable_trace(tmp_path):
    """R-CAP-4, R-DATA-3: kill -9 mid-run leaves a trace that loads and a .partial meta."""
    with ServerThread(FakeJetstream(rate=200).app()) as srv:
        p = _cli(tmp_path, srv.port, "--name", "crash", "--keep-fraction", "1")
        try:
            _wait_lines(tmp_path / "crash.jsonl", 30)
        finally:
            p.send_signal(signal.SIGKILL)
            p.communicate(timeout=10)
    assert (tmp_path / "crash.meta.json.partial").exists() and not (tmp_path / "crash.meta.json").exists()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        t = Trace.load(tmp_path, "crash")
    assert len(t.items) >= 30 and t.meta_kind == "partial"


def test_sigint_finalises(tmp_path):
    """R-CAP-9: SIGINT drains, writes the final meta with file_sha256 and exits 0."""
    with ServerThread(FakeJetstream(rate=200).app()) as srv:
        p = _cli(tmp_path, srv.port, "--name", "clean", "--keep-fraction", "1")
        _wait_lines(tmp_path / "clean.jsonl", 20)
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=20)
    assert p.returncode == 0, err
    meta = json.loads((tmp_path / "clean.meta.json").read_text())
    raw = (tmp_path / "clean.jsonl").read_bytes()
    assert meta["file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert not (tmp_path / "clean.meta.json.partial").exists()
    c = meta["counts"]
    assert c["seen"] == c["kept"] + sum(c["dropped"].values())


def test_no_event_timeout_exits_2(tmp_path):
    """R-CAP-8: no inbound event within first_event_timeout_s -> exit status 2 with a helpful message."""
    p = _cli(tmp_path, 9, "--name", "none", "--keep-fraction", "1", "--set", "capture.first_event_timeout_s=1.5")
    out, err = p.communicate(timeout=30)
    assert p.returncode == 2
    assert "127.0.0.1" in err and "curl" in err and "Alternative" in err
    assert not (tmp_path / "none.jsonl").exists()       # no empty trace is left behind


def test_cli_missing_keep_fraction(tmp_path):
    """R-CAP-1/2 through the command line."""
    p = _cli(tmp_path, 9, "--name", "x")
    out, err = p.communicate(timeout=30)
    assert p.returncode == 1 and "--probe" in err


@pytest.mark.slow
def test_soak_1000_frames_per_second(tmp_path):
    """R-CAP-10 (soak, --runslow): 1,000 frames/s for 60 s, queue_full = 0, CPU time of the capture
    process below half the wall time. The measured numbers are printed."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with ServerThread(FakeJetstream(rate=1000, mix=True).app()) as srv:
        t0 = time.time()
        p = _cli(tmp_path, srv.port, "--name", "soak", "--keep-fraction", "0.05", "--duration-s", "60")
        out, err = p.communicate(timeout=120)
        wall = time.time() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    meta = json.loads((tmp_path / "soak.meta.json").read_text())
    print(f"\n[soak] seen={meta['counts']['seen']} kept={meta['counts']['kept']} "
          f"queue_full={meta['counts']['dropped']['queue_full']} cpu={cpu:.1f}s wall={wall:.1f}s "
          f"({cpu / wall:.1%} of one core)")
    assert p.returncode == 0, err
    assert meta["counts"]["seen"] >= 50_000
    assert meta["counts"]["dropped"]["queue_full"] == 0
    assert cpu < 0.5 * wall
