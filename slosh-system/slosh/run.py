"""One complete run: start the engine, wait until it is ready, replay the stream, wait for the
engine to finish, then evaluate.

    python -m slosh.run --set policy.name=slosh --set workload.kind=flash --set run.name=demo
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

from .config import ROOT, add_common_args, load_config, run_dir, run_name, topic_name
from .runlog import read_jsonl


def _tail(path: pathlib.Path, n: int = 25) -> str:
    try:
        return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)[-n:])
    except OSError:
        return ""


def run_single(config_paths: list[str], overrides: list[str], name: str | None = None,
               evaluate: bool = True) -> pathlib.Path:
    cfg = load_config(config_paths, overrides)
    name = name or run_name(cfg)
    overrides = list(overrides) + [f"run.name={name}"]
    cfg = load_config(config_paths, overrides)
    out = run_dir(cfg, name)
    overrides.append(f"kafka.topic={topic_name(cfg, name)}")
    args = [a for c in config_paths for a in ("--config", str(c))] + [a for o in overrides for a in ("--set", o)]
    for f in ("ready", "run_meta.json", "summary.json", "items.jsonl", "windows.jsonl", "telemetry.jsonl"):
        (out / f).unlink(missing_ok=True)

    eng_log, rep_log = open(out / "engine.log", "w"), open(out / "replayer.log", "w")
    print(f"[run] {name}: starting engine (log: {out / 'engine.log'})", flush=True)
    eng = subprocess.Popen([sys.executable, "-m", "slosh.engine", *args], cwd=ROOT,
                           stdout=eng_log, stderr=subprocess.STDOUT)
    rep = None
    try:
        t0 = time.time()
        while not (out / "ready").exists():
            if eng.poll() is not None:
                raise RuntimeError(f"engine exited during start-up:\n{_tail(out / 'engine.log')}")
            if time.time() - t0 > 900:
                raise RuntimeError("engine did not become ready within 15 minutes")
            time.sleep(0.5)
        print(f"[run] engine ready after {time.time() - t0:.0f}s; replaying the stream", flush=True)
        rep = subprocess.Popen([sys.executable, "-m", "slosh.replayer", *args], cwd=ROOT,
                               stdout=rep_log, stderr=subprocess.STDOUT)
        last = 0.0
        while eng.poll() is None:
            if rep.poll() not in (None, 0):
                raise RuntimeError(f"replayer failed:\n{_tail(out / 'replayer.log')}")
            if time.time() - last > 15:
                tel = read_jsonl(out / "telemetry.jsonl")
                if tel:
                    t = tel[-1]
                    extra = "".join(f" {k}={t[k]}" for k in ("mean_pi", "mean_alpha", "drop_prob") if k in t)
                    print(f"[run] t={t['t']:.0f}s arrivals/s={t['arrivals']} backlog={t['backlog']:.1f}s "
                          f"windows={t['windows_emitted']} guard={t['guards']}{extra}", flush=True)
                last = time.time()
            time.sleep(1.0)
        if eng.returncode != 0:
            raise RuntimeError(f"engine failed:\n{_tail(out / 'engine.log')}")
    except BaseException:
        for p in (rep, eng):
            if p is not None and p.poll() is None:
                p.terminate()
        raise
    finally:
        eng_log.close()
        rep_log.close()
    print(f"[run] finished in {time.time() - t0:.0f}s", flush=True)
    if evaluate:
        from .evaluate import evaluate_run
        s = evaluate_run(out)
        keys = ("slo_violation_rate", "latency_p99_s", "tv_mean", "ci_coverage", "tier3_calls_per_1k")
        print("[run] " + "  ".join(f"{k}={s.get(k)}" for k in keys), flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the engine and the replayer together, then evaluate.")
    add_common_args(ap)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    out = run_single(args.config, args.overrides, evaluate=not args.no_eval)
    print(json.dumps({"run_dir": str(out)}))


if __name__ == "__main__":
    main()
