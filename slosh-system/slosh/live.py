"""Live session: the engine processes a public stream as it happens.

    python -m slosh.live --source bluesky --config configs/live-bluesky.yaml --record bsky-live-1 \\
        --duration-s 600 --keep-fraction 0.02 --dashboard

Steps: check Kafka; start the engine (its own start-up health check verifies both models); wait
until it is ready; start `slosh.capture` in publish mode (recording to --record NAME if given);
optionally start the dashboard; print the engine's telemetry every 15 seconds. A finite session
(--duration-s) ends by itself: the capture sends end-of-stream markers and the engine drains and
stops. Ctrl+C stops the capture first (so the recording is finalised), then the engine, then the
dashboard. Live mode is a demonstration and a validity check; policies are compared on replays.

A live run recorded with --record can be scored afterwards: label the recording with the reference
model and evaluate the run (the commands are printed at the end). The run's run_config.json then
names the recording as dataset.trace.eval, because its item ids are the recording's ids.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import pathlib
import shlex
import signal
import subprocess
import sys
import time
import warnings

from .config import ROOT, add_common_args, load_config, resolve, run_dir, topic_name
from .runlog import read_jsonl

READY_LIMIT_S = 900
STOP_WAIT_S = 10


def _tail(path: pathlib.Path, n: int = 25) -> str:
    try:
        return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)[-n:])
    except OSError:
        return ""


def _last_line(path: pathlib.Path, prefix: str) -> str | None:
    try:
        lines = [x for x in path.read_text(encoding="utf-8", errors="replace").splitlines() if x.startswith(prefix)]
    except OSError:
        return None
    return lines[-1] if lines else None


class Live:
    def __init__(self, args, cfg: dict):
        self.args, self.cfg = args, cfg
        self.procs: dict[str, subprocess.Popen] = {}
        self.logs: list = []
        self.stop_requested = 0

    def _signal(self, signum, frame) -> None:
        self.stop_requested += 1
        if self.stop_requested >= 2:
            print("\n[live] second interrupt: terminating everything now", flush=True)
            for p in self.procs.values():
                if p.poll() is None:
                    p.kill()
            raise SystemExit(130)
        print("\n[live] stopping: capture first, then the engine (Ctrl+C again to kill everything)", flush=True)

    def _start(self, key: str, cmd: list[str], log: pathlib.Path) -> subprocess.Popen:
        fh = open(log, "w")
        self.logs.append(fh)
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs[key] = p
        print(f"[live] {key} started (pid {p.pid}, log {log})", flush=True)
        return p

    @staticmethod
    def _wait(p: subprocess.Popen | None, limit: float) -> bool:
        if p is None:
            return True
        try:
            p.wait(limit)
            return True
        except subprocess.TimeoutExpired:
            return False

    def _stop(self, key: str, limit: float, sig=signal.SIGINT) -> None:
        p = self.procs.get(key)
        if p is None or p.poll() is not None:
            return
        p.send_signal(sig)
        if not self._wait(p, limit):
            print(f"[live] {key} did not stop within {limit:g}s; terminating it", flush=True)
            p.terminate()
            if not self._wait(p, 5):
                p.kill()
                p.wait()

    def run(self) -> int:
        a, cfg = self.args, self.cfg
        k = cfg["kafka"]
        from .kafka_utils import check_broker

        try:
            asyncio.run(check_broker(k["bootstrap"]))
        except Exception as exc:  # noqa: BLE001
            print(f"[live] Kafka is not reachable at {k['bootstrap']} ({exc}); start it with `docker compose up -d` "
                  "(or bash scripts/kafka_local.sh)", file=sys.stderr)
            return 1
        print(f"[live] Kafka OK at {k['bootstrap']}", flush=True)
        if cfg["policy"].get("peak_rate_hint") is None and cfg["policy"]["V"] == "auto":
            print("[live] WARNING policy.peak_rate_hint is not set: live mode has no schedule, so the engine falls "
                  "back to V=0.5. Set it to about 2.4 x ref_capacity (slosh.calibrate), e.g. "
                  "--set policy.peak_rate_hint=6.0", flush=True)
        keep = a.keep_fraction if a.keep_fraction is not None else cfg["capture"]["keep_fraction"]
        if keep is None:
            print("[live] error: --keep-fraction is required (or capture.keep_fraction in the config); choose it with "
                  f"python -m slosh.capture --source {a.source or cfg['capture']['source']} --probe 60 "
                  "--target-rate 1.5", file=sys.stderr)
            return 1
        name = cfg["run"]["name"] or time.strftime("live-%Y%m%d-%H%M%S")
        topic = topic_name(cfg, name)
        out = run_dir(cfg, name)
        for f in ("ready", "run_meta.json", "summary.json", "items.jsonl", "windows.jsonl", "telemetry.jsonl"):
            (out / f).unlink(missing_ok=True)
        overrides = list(a.overrides) + [f"run.name={name}", f"kafka.topic={topic}"]
        common = [x for c in a.config for x in ("--config", str(c))] + [x for o in overrides for x in ("--set", o)]
        signal.signal(signal.SIGINT, self._signal)
        signal.signal(signal.SIGTERM, self._signal)
        code = 0
        try:
            eng = self._start("engine", [sys.executable, "-m", "slosh.engine", *common], out / "engine.log")
            t0 = time.time()
            while not (out / "ready").exists():
                if eng.poll() is not None:
                    print(f"[live] the engine exited during start-up:\n{_tail(out / 'engine.log')}", file=sys.stderr)
                    return 1
                if time.time() - t0 > READY_LIMIT_S:
                    print("[live] the engine did not become ready within 15 minutes", file=sys.stderr)
                    return 1
                if self.stop_requested:
                    return 130
                time.sleep(0.5)
            print(f"[live] engine ready after {time.time() - t0:.0f}s (run {name}, topic {topic})", flush=True)
            cap = [sys.executable, "-m", "slosh.capture", *common, "--publish", name, "--keep-fraction", str(keep)]
            if a.source:
                cap += ["--source", a.source]
            cap += ["--name", a.record] if a.record else ["--no-record"]
            if a.duration_s:
                cap += ["--duration-s", str(a.duration_s)]
            capture = self._start("capture", cap, out / "capture.log")
            if a.dashboard:
                import importlib.util

                if importlib.util.find_spec("streamlit") is not None:
                    self._start("dashboard", [sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                                              "--server.headless", "true", "--server.port", str(a.dashboard_port)],
                                out / "dashboard.log")
                    print(f"[live] dashboard: http://localhost:{a.dashboard_port}  (choose run {name})", flush=True)
                else:
                    print("[live] WARNING streamlit is not installed (pip install streamlit); no dashboard", flush=True)
            last = 0.0
            while True:
                if self.stop_requested:
                    break
                if capture.poll() is not None:
                    if capture.returncode not in (0, None):
                        print(f"[live] capture failed ({capture.returncode}):\n{_tail(out / 'capture.log')}",
                              file=sys.stderr)
                        code = 1
                    break
                if eng.poll() is not None:
                    print(f"[live] the engine stopped unexpectedly:\n{_tail(out / 'engine.log')}", file=sys.stderr)
                    code = 1
                    break
                if time.time() - last > 15:
                    tel = read_jsonl(out / "telemetry.jsonl")
                    if tel:
                        t = tel[-1]
                        extra = "".join(f" {x}={t[x]}" for x in ("mean_pi", "mean_alpha", "drop_prob") if x in t)
                        print(f"[live] t={t['t']:.0f}s arrivals/s={t['arrivals']} backlog={t['backlog']:.1f}s "
                              f"windows={t['windows_emitted']} guard={t['guards']}{extra}", flush=True)
                    status = _last_line(out / "capture.log", "[capture]")
                    if status:
                        print(f"[live] {status}", flush=True)
                    last = time.time()
                time.sleep(0.5)
            if self.stop_requested:
                self._stop("capture", STOP_WAIT_S)
                self._stop("engine", 30)
            elif capture.returncode == 0 and a.duration_s:
                limit = float(cfg["policy"]["max_drain_s"]) + 60
                print(f"[live] capture finished; waiting for the engine to drain (at most {limit:.0f}s)", flush=True)
                t1 = time.time()
                while eng.poll() is None and time.time() - t1 < limit and not self.stop_requested:
                    time.sleep(0.5)
                self._stop("engine", 30)
            else:
                self._stop("capture", STOP_WAIT_S)
                self._stop("engine", 30)
        finally:
            for key in ("capture", "engine"):
                if key in self.procs and self.procs[key].poll() is None:
                    self._stop(key, STOP_WAIT_S)
            if "dashboard" in self.procs:
                self._stop("dashboard", 5, signal.SIGTERM)
            for fh in self.logs:
                fh.close()
        self._finish(name, out)
        return code

    def _finish(self, name: str, out: pathlib.Path) -> None:
        a, cfg = self.args, self.cfg
        print(f"[live] run folder: {out}", flush=True)
        if not a.record:
            return
        d = resolve(cfg["dataset"]["trace"]["dir"])
        if not (d / f"{a.record}.jsonl").exists():
            print(f"[live] the recording {a.record} was not written (see {out / 'capture.log'})", flush=True)
            return
        from .trace import Trace

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = Trace.load(d, a.record)
        dur = max(math.floor(trace.duration_s) + 1, int(math.ceil(a.duration_s or 0)))
        rc = out / "run_config.json"
        if rc.exists():
            run_cfg = json.loads(rc.read_text())
            resolved = run_cfg.setdefault("_resolved", {})
            resolved["live_record"] = a.record
            resolved["engine_trace_eval"] = run_cfg["dataset"]["trace"]["eval"]
            run_cfg["dataset"]["trace"]["eval"] = a.record     # item ids are the recording's ids (R-LIV-4)
            rc.write_text(json.dumps(run_cfg, indent=2))
        cfgs = " ".join(f"--config {shlex.quote(str(c))}" for c in a.config)
        sets = " ".join(f"--set {shlex.quote(o)}" for o in a.overrides)
        base = " ".join(x for x in (cfgs, sets) if x)
        print(f"[live] recording {a.record}: {len(trace.items)} items. To score this live run:", flush=True)
        print(f"  python -m slosh.reference {base} --set dataset.trace.eval={a.record} --excerpt 0-{dur}", flush=True)
        print(f"  python -m slosh.evaluate {out}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Live session: engine + capture of a public stream (+ dashboard).")
    add_common_args(ap)
    ap.add_argument("--source", choices=("bluesky", "wikipedia"), default=None, help="capture.source")
    ap.add_argument("--record", metavar="NAME", default=None, help="also record the stream as data/traces/NAME.jsonl")
    ap.add_argument("--duration-s", type=float, default=None, help="end the session after this many seconds")
    ap.add_argument("--keep-fraction", type=float, default=None, help="capture.keep_fraction (choose with --probe)")
    ap.add_argument("--dashboard", action="store_true", help="also start the Streamlit dashboard")
    ap.add_argument("--dashboard-port", type=int, default=8501)
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
    except (ValueError, KeyError) as exc:
        print(f"[live] error: {exc}", file=sys.stderr)
        sys.exit(1)
    tr = cfg["dataset"]["trace"]
    if args.record and args.record in (tr.get("eval"), tr.get("warmup")):
        print(f"[live] error: --record {args.record} would overwrite a configured recording; choose a new name such as "
              "bsky-live-1", file=sys.stderr)
        sys.exit(1)
    if args.record and (resolve(tr["dir"]) / f"{args.record}.jsonl").exists():
        print(f"[live] error: recording {args.record} already exists; choose a new --record name", file=sys.stderr)
        sys.exit(1)
    sys.exit(Live(args, cfg).run())


if __name__ == "__main__":
    main()
