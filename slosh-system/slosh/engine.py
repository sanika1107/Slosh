"""The SLOSH stream operator (proposal Section 7).

Data plane:  Kafka input topic -> Tier-1 proxy (every item) -> policy routing ->
             priority queues (earliest window deadline first) -> Tier-2 / Tier-3 LLM workers ->
             tumbling-window aggregator -> estimator -> results topic and run logs.
Control plane: telemetry -> policy.control_step() every control interval.

Run it with `python -m slosh.engine --set run.name=demo`, then start the replayer with the
same run name, or let `python -m slosh.run` start both.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import signal
import sys
import time
import traceback

import aiohttp

from .sources.base import client_ssl_context
from .config import (add_common_args, load_calibration, load_config, redacted, run_dir, run_name, tag,
                     topic_name)
from .controller import Controller, auto_V
from .estimator import summarize
from .kafka_utils import ensure_topic, make_consumer, make_producer
from .llm import LLMClient
from .policies import make_policy
from .proxy import ProxyModel
from .runlog import JsonlWriter
from .tasks import get_task, load_eval_items, load_warmup_items
from .workloads import build_schedule

KIND_RANK = {"escalate": 0, "defer": 0, "ref": 0, "audit": 1}


class Window:
    __slots__ = ("wid", "start", "end", "deadline", "items", "pending", "closed", "emitted")

    def __init__(self, wid: int, length: float, deadline: float):
        self.wid = wid
        self.start = wid * length
        self.end = self.start + length
        self.deadline = self.end + deadline
        self.items: list[ItemState] = []
        self.pending = 0
        self.closed = False
        self.emitted = False


class ItemState:
    __slots__ = ("seq", "item_id", "text", "event_ts", "recv_ts", "win", "h1", "g1", "z", "route",
                 "R", "pi", "alpha", "K_sel", "K_done", "deferred", "h2", "g2", "hhat", "y",
                 "A_sel", "A_done", "jobs", "t2", "t3")

    def __init__(self, seq, item_id, text, event_ts, recv_ts, win, h1, g1, z):
        self.seq, self.item_id, self.text = seq, item_id, text
        self.event_ts, self.recv_ts, self.win = event_ts, recv_ts, win
        self.h1, self.g1, self.z = h1, g1, z
        self.route = ""
        self.R = self.K_sel = self.K_done = self.deferred = self.A_sel = self.A_done = False
        self.pi, self.alpha = 1.0, 0.0
        self.h2 = self.g2 = self.hhat = self.y = None
        self.jobs: list[Job] = []
        self.t2 = self.t3 = None

    @property
    def final(self) -> int:
        for label in (self.y, self.hhat, self.h2):
            if label is not None:
                return label
        return self.h1

    def record(self) -> dict:
        return {
            "seq": self.seq, "item_id": self.item_id, "event_ts": round(self.event_ts, 3),
            "h1": self.h1, "g1": round(self.g1, 4), "z": self.z, "route": self.route,
            "R": self.R, "pi": round(self.pi, 6), "alpha": round(self.alpha, 6),
            "K_sel": self.K_sel, "K_done": self.K_done, "deferred": self.deferred,
            "h2": self.h2, "g2": None if self.g2 is None else round(self.g2, 4),
            "hhat": self.hhat, "y": self.y, "A_sel": self.A_sel, "A_done": self.A_done,
            "final": self.final, "t2": self.t2, "t3": self.t3,
        }


class Job:
    __slots__ = ("key", "item", "tier", "kind", "started", "done", "cancelled")

    def __init__(self, key, item, tier, kind):
        self.key, self.item, self.tier, self.kind = key, item, tier, kind
        self.started = self.done = self.cancelled = False

    def __lt__(self, other: "Job") -> bool:
        return self.key < other.key


class Engine:
    def __init__(self, cfg: dict, name: str, out, topic: str):
        self.cfg, self.name, self.dir, self.topic = cfg, name, out, topic
        self.task = get_task(cfg)
        self.C = self.task.n_classes
        self.rng = random.Random(int(cfg["run"]["seed"]) * 7919 + 17)
        w, p = cfg["window"], cfg["policy"]
        self.T, self.D = float(w["length_s"]), float(w["deadline_s"])
        self.grace, self.margin = float(w["grace_s"]), float(w["guard_margin_s"])
        self.calib = load_calibration(cfg) or {}
        self.t0 = time.time()

        warm = load_warmup_items(cfg)
        self.proxy = ProxyModel(self.C, seed=0).fit(warm, seed=0)  # identical start for every policy

        s2 = float(self.calib.get("tier2", {}).get("work_s", 0.2))
        s3 = float(self.calib.get("tier3", {}).get("work_s", 1.0))
        # Time a window can wait for its LLM work and still meet the deadline.
        self.slack = max(self.D - self.grace - self.margin, 0.0)
        self.free_backlog = float(p["free_backlog_frac"]) * self.slack
        self.V, self.V_note = self._choose_V(s2, s3)
        self.controller = Controller(p, self.C, s2, s3, self.V, self.free_backlog)
        self.policy = make_policy(self)

        self.temps = {}
        for tier in (2, 3):
            t = cfg["models"][f"tier{tier}"]["temperature_scale"]
            if t == "auto":
                t = self.calib.get(f"tier{tier}", {}).get("temperature", 1.0)
            self.temps[tier] = float(t)

        self.windows: dict[int, Window] = {}
        self.closed_upto = -1
        self.qcount = {2: 0, 3: 0}
        self.inflight = {2: 0, 3: 0}
        self.calls = {2: 0, 3: 0}
        self.failures = {2: 0, 3: 0}
        self.busy_s = {2: 0.0, 3: 0.0}
        self.cancelled_jobs = {2: 0, 3: 0}
        self.cancelled_results = {2: 0, 3: 0}
        self.tick = {"arrivals": 0, 2: 0, 3: 0}
        self.n_received = 0
        self.late = 0
        self.windows_emitted = 0
        self.windows_missed = 0
        self.guards = 0
        self.positions: dict = {}
        self.eos_parts: set[int] = set()
        self.eos_expected: int | None = None
        self.stream_ended = False
        self.stream_end_ts = None
        self.error: BaseException | None = None
        self.t0 = time.time()

        self.w_items = JsonlWriter(out / "items.jsonl")
        self.w_windows = JsonlWriter(out / "windows.jsonl")
        self.w_tel = JsonlWriter(out / "telemetry.jsonl")

    # ------------------------------------------------------------------ setup
    def _choose_V(self, s2: float, s3: float) -> tuple[float, str]:
        V = self.cfg["policy"]["V"]
        if V != "auto":
            return float(V), "configured"
        hint = self.cfg["policy"].get("peak_rate_hint")
        if hint is not None:            # live mode: no schedule exists, so the peak rate is given
            return auto_V(0.25 * self.slack, float(hint), s2, s3), f"auto (peak hint {float(hint):.2f} items/s)"
        try:
            sched = build_schedule(self.cfg, load_eval_items(self.cfg), self.calib.get("ref_capacity"),
                                   int(self.cfg["run"]["seed"]))
            target = 0.25 * self.slack
            return auto_V(target, sched.peak_rate, s2, s3), f"auto (peak {sched.peak_rate:.2f} items/s)"
        except Exception as exc:  # noqa: BLE001
            self.log(f"WARNING: cannot build the arrival schedule to derive V ({exc}); using V=0.5. For a live "
                     "stream set the expected peak rate, e.g. --set policy.peak_rate_hint=6.0 (items/s)")
            return 0.5, f"fallback 0.5 ({exc})"

    def log(self, msg: str) -> None:
        print(f"[engine {time.time() - self.t0:7.1f}s] {msg}", flush=True)

    # ------------------------------------------------------------ data plane
    def backlog(self, tier: int) -> float:
        return (self.qcount[tier] + self.inflight[tier]) * self.controller.s[tier]

    def backlog_total(self) -> float:
        return self.backlog(2) + self.backlog(3)

    def enqueue(self, it: ItemState, tier: int, kind: str) -> None:
        job = Job((it.win.deadline, KIND_RANK[kind], it.seq), it, tier, kind)
        it.jobs.append(job)
        it.win.pending += 1
        self.qcount[tier] += 1
        self.queues[tier].put_nowait(job)

    def feedback(self, it: ItemState, y: int) -> None:
        if it.text:
            self.proxy.feedback(it.text, y)

    def ingest(self, msgs: list[dict]) -> None:
        now = time.time()
        labels, confs = self.proxy.predict([m["text"] for m in msgs])
        for m, h1, g1 in zip(msgs, labels, confs):
            ev = float(m["event_ts"])
            wid = int(ev // self.T)
            win = self.windows.get(wid)
            if win is None:
                if wid <= self.closed_upto:
                    self.late += 1
                    continue
                win = self.windows[wid] = Window(wid, self.T, self.D)
            if win.closed:
                self.late += 1
                continue
            h1, g1 = int(h1), float(g1)
            it = ItemState(m["seq"], m["item_id"], m["text"], ev, now, win, h1, g1,
                           self.controller.stratum(h1, g1))
            win.items.append(it)
            self.n_received += 1
            self.tick["arrivals"] += 1
            self.policy.route(it)

    async def consume_loop(self) -> None:
        while not self.stream_ended:
            batch = await self.consumer.getmany(timeout_ms=100, max_records=500)
            msgs = []
            for tp, records in batch.items():
                for r in records:
                    self.positions[tp] = r.offset + 1
                    v = r.value
                    if v.get("type") == "eos":
                        self.eos_parts.add(tp.partition)
                        self.eos_expected = int(v.get("partitions", 1))
                    else:
                        msgs.append(v)
            if msgs:
                self.ingest(msgs)
            if self.eos_expected and len(self.eos_parts) >= self.eos_expected:
                self.stream_ended, self.stream_end_ts = True, time.time()
                self.log(f"end of stream: {self.n_received} items received ({self.late} late)")

    async def worker(self, tier: int) -> None:
        q, client = self.queues[tier], self.clients[tier]
        conc = int(self.cfg["models"][f"tier{tier}"]["concurrency"])
        while True:
            job = await q.get()
            if job.cancelled:
                continue
            self.qcount[tier] -= 1
            self.inflight[tier] += 1
            job.started = True
            res = await client.classify(job.item.text or "")
            self.inflight[tier] -= 1
            self.calls[tier] += 1
            self.tick[tier] += 1
            self.busy_s[tier] += res.latency
            self.controller.observe_service(tier, res.latency, conc)
            if not res.ok:
                self.failures[tier] += 1
                if self.failures[tier] <= 5 or self.failures[tier] % 100 == 0:
                    self.log(f"tier {tier} call failed ({self.failures[tier]} so far): {res.error}")
            if job.cancelled:
                # The deadline guard already emitted this window; keep the label for learning only.
                self.cancelled_results[tier] += 1
                if tier == 3 and res.ok and self.policy.online_proxy:
                    self.feedback(job.item, res.label)
                continue
            job.done = True
            if tier == 2:
                job.item.t2 = round(res.latency, 4)
            else:
                job.item.t3 = round(res.latency, 4)
            self.policy.on_result(job, res)
            job.item.win.pending -= 1

    def cancel(self, win: Window) -> int:
        n = 0
        for it in win.items:
            for job in it.jobs:
                if not job.done and not job.cancelled:
                    job.cancelled = True
                    if not job.started:
                        self.qcount[job.tier] -= 1
                    win.pending -= 1
                    self.cancelled_jobs[job.tier] += 1
                    n += 1
        return n

    async def emit(self, win: Window, guard: bool, missed: bool = False) -> None:
        now = time.time()
        records = [it.record() for it in win.items]
        est = summarize(records, self.C, float(self.cfg["window"]["confidence"]), self.policy.reported,
                        moments=self.controller.moments())
        rec = {
            "wid": win.wid, "start": win.start, "end": win.end, "deadline": win.deadline,
            "emit_ts": round(now, 3), "latency_s": round(now - win.end, 3),
            "status": "missed" if missed else "emitted", "guard": guard, "policy": self.policy.name,
            "estimator": self.policy.reported,
            "n_kept": sum(r["K_sel"] for r in records), "n_kept_done": sum(r["K_done"] for r in records),
            "n_audit": sum(r["A_sel"] for r in records), "n_audit_done": sum(r["A_done"] for r in records),
            **est,
        }
        self.w_windows.write(rec)
        for r in records:
            r["wid"] = win.wid
            self.w_items.write(r)
        if not missed:
            await self.producer.send(self.cfg["kafka"]["results_topic"], {
                "run": self.name, "window_start": win.start, "window_end": win.end,
                "emitted_at": rec["emit_ts"], "n_items": est["n_items"], "labels": list(self.task.labels),
                "counts": est["counts"], "ci_lo": est["ci_lo"], "ci_hi": est["ci_hi"],
                "proportions": est["proportions"], "guard": guard,
            })
        self.controller.on_window_emitted(guard or missed)
        win.emitted = True
        self.windows_emitted += 0 if missed else 1
        self.windows_missed += 1 if missed else 0
        self.guards += int(guard)
        for it in win.items:
            it.text = None
            it.jobs = []

    async def window_loop(self) -> None:
        max_drain = float(self.cfg["policy"]["max_drain_s"])
        while True:
            now = time.time()
            for wid in sorted(self.windows):
                win = self.windows[wid]
                if not win.closed and now >= win.end + self.grace:
                    win.closed = True
                    self.closed_upto = max(self.closed_upto, wid)
                if win.closed and not win.emitted:
                    if win.pending <= 0:
                        await self.emit(win, guard=False)
                    elif self.policy.uses_guard and now >= win.deadline - self.margin:
                        self.cancel(win)
                        await self.emit(win, guard=True)
            for wid in [k for k, v in self.windows.items() if v.emitted]:
                del self.windows[wid]
            if self.stream_ended:
                if not self.windows:
                    return
                if now - self.stream_end_ts > max_drain:
                    self.log(f"max_drain_s reached: {len(self.windows)} windows never finished")
                    for wid in sorted(self.windows):
                        win = self.windows[wid]
                        self.cancel(win)
                        await self.emit(win, guard=False, missed=True)
                    self.windows.clear()
                    return
            await asyncio.sleep(0.05)

    # --------------------------------------------------------- control plane
    async def control_loop(self) -> None:
        dt = float(self.cfg["policy"]["control_interval_s"])
        while True:
            self.policy.control_step()
            await asyncio.sleep(dt)

    def lag(self) -> int:
        """Records waiting in Kafka behind the consumer (0 for partitions not assigned right now)."""
        total = 0
        assigned = self.consumer.assignment()
        for tp, pos in list(self.positions.items()):
            if tp not in assigned:
                continue
            try:
                hw = self.consumer.highwater(tp)
            except AssertionError:      # partition revoked during a rebalance
                continue
            if hw is not None:
                total += max(hw - pos, 0)
        return total

    async def telemetry_loop(self) -> None:
        k = 0
        while True:
            await asyncio.sleep(1.0)
            now = time.time()
            rec = {
                "ts": round(now, 3), "t": round(now - self.t0, 2),
                "arrivals": self.tick["arrivals"], "done2": self.tick[2], "done3": self.tick[3],
                "q2": self.qcount[2], "q3": self.qcount[3],
                "inflight2": self.inflight[2], "inflight3": self.inflight[3],
                "backlog2": round(self.backlog(2), 3), "backlog3": round(self.backlog(3), 3),
                "backlog": round(self.backlog_total(), 3),
                "windows_emitted": self.windows_emitted, "guards": self.guards,
                "late": self.late, "lag": self.lag(), "proxy_updates": self.proxy.updates,
                **self.policy.telemetry(),
            }
            self.tick = {"arrivals": 0, 2: 0, 3: 0}
            self.w_tel.write(rec)
            for w in (self.w_tel, self.w_windows, self.w_items):
                w.flush()
            k += 1
            if k % 5 == 0:
                extra = " ".join(f"{a}={b}" for a, b in self.policy.telemetry().items()
                                 if a in ("mean_pi", "mean_alpha", "eligible_share", "drop_prob"))
                self.log(f"received={self.n_received} q2={rec['q2']} q3={rec['q3']} backlog={rec['backlog']:.1f}s "
                         f"windows={self.windows_emitted} guard={self.guards} {extra}")

    # -------------------------------------------------------------- lifecycle
    async def _guarded(self, coro, name: str) -> None:
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
            self.log(f"task '{name}' crashed:\n{traceback.format_exc()}")
        finally:
            if name in ("window_loop",) or self.error is not None:
                self.finished.set()

    async def run(self) -> None:
        self.finished = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):   # Ctrl+C or terminate: shut down cleanly
            try:
                loop.add_signal_handler(sig, self._stop_requested)
            except (NotImplementedError, RuntimeError):
                pass
        self.queues = {2: asyncio.PriorityQueue(), 3: asyncio.PriorityQueue()}
        kcfg = self.cfg["kafka"]
        self.log(f"run '{self.name}' policy={self.policy.name} topic={self.topic} V={self.V:.4g} ({self.V_note})")
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, ssl=client_ssl_context())) as session:
            self.clients = {}
            for tier in self.policy.tiers:
                client = LLMClient(self.cfg["models"][f"tier{tier}"], self.task, session, self.temps[tier])
                res = await client.check()
                self.log(f"tier {tier} model '{client.name}' ready (health check {res.latency:.2f}s)")
                self.clients[tier] = client
            await ensure_topic(kcfg["bootstrap"], self.topic, int(kcfg["partitions"]))
            await ensure_topic(kcfg["bootstrap"], kcfg["results_topic"], 1)
            self.consumer = make_consumer(kcfg["bootstrap"], self.topic, f"slosh-{tag(self.name)}")
            self.producer = make_producer(kcfg["bootstrap"])
            await self.consumer.start()
            await self.producer.start()
            self.t0 = time.time()
            self.policy.control_step()
            (self.dir / "ready").write_text(str(self.t0))
            self.log("ready: waiting for the replayer")
            tasks = [
                asyncio.create_task(self._guarded(self.consume_loop(), "consume_loop")),
                asyncio.create_task(self._guarded(self.window_loop(), "window_loop")),
                asyncio.create_task(self._guarded(self.control_loop(), "control_loop")),
                asyncio.create_task(self._guarded(self.telemetry_loop(), "telemetry_loop")),
            ]
            for tier in self.policy.tiers:
                for _ in range(int(self.cfg["models"][f"tier{tier}"]["concurrency"])):
                    tasks.append(asyncio.create_task(self._guarded(self.worker(tier), f"worker{tier}")))
            try:
                await self.finished.wait()
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await self.consumer.stop()
                await self.producer.stop()
                self._write_meta()
                for w in (self.w_tel, self.w_windows, self.w_items):
                    w.close()
        if self.error is not None:
            raise SystemExit(f"engine stopped because of an error: {self.error}")
        self.log(f"done: {self.windows_emitted} windows emitted, {self.guards} needed the guard, "
                 f"{self.windows_missed} never finished")

    def _stop_requested(self) -> None:
        self.log("stop requested: shutting down")
        self.stopped_by_signal = True
        self.finished.set()

    def _write_meta(self) -> None:
        meta = {
            "run": self.name, "policy": self.policy.name, "topic": self.topic,
            "start_ts": self.t0, "end_ts": time.time(), "stream_end_ts": self.stream_end_ts,
            "items_received": self.n_received, "late_items": self.late,
            "calls": self.calls, "failures": self.failures, "busy_s": self.busy_s,
            "cancelled_jobs": self.cancelled_jobs, "cancelled_results": self.cancelled_results,
            "windows_emitted": self.windows_emitted, "windows_missed": self.windows_missed,
            "guards": self.guards, "V": self.V, "V_note": self.V_note, "temperatures": self.temps,
            "proxy_updates": self.proxy.updates,
            "concurrency": {t: self.cfg["models"][f"tier{t}"]["concurrency"] for t in (2, 3)},
            "models": {t: self.cfg["models"][f"tier{t}"]["model"] for t in (2, 3)},
            "base_urls": {t: self.cfg["models"][f"tier{t}"]["base_url"] for t in (2, 3)},
            "dataset_source": self.cfg["dataset"]["source"],
            "workload_kind": self.cfg["workload"]["kind"],
            "trace": self.cfg["dataset"]["trace"]["eval"] if self.cfg["dataset"]["source"] == "trace" else None,
            "error": None if self.error is None else str(self.error),
            "stopped_by_signal": getattr(self, "stopped_by_signal", False),
        }
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the SLOSH stream operator.")
    add_common_args(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    name = run_name(cfg)
    out = run_dir(cfg, name)
    topic = topic_name(cfg, name)
    (out / "run_config.json").write_text(json.dumps({**redacted(cfg), "_resolved": {"run": name, "topic": topic}},
                                                    indent=2))
    try:
        asyncio.run(Engine(cfg, name, out, topic).run())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)


if __name__ == "__main__":
    main()
