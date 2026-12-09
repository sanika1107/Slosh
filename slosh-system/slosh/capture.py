"""Record and/or publish a public text stream.

    python -m slosh.capture --source bluesky --probe 60 --target-rate 1.5          # choose keep_fraction
    python -m slosh.capture --source bluesky --name bsky-eval --duration-s 14400 --keep-fraction 0.02
    python -m slosh.capture --source bluesky --publish live-1 --no-record --keep-fraction 0.02   # live mode

One reader task takes events from the stream adapter and puts them on a bounded queue; one
processor task filters, sanitises and thins them (slosh/sources/pipeline.py) and hands kept items
to the sinks. The record sink writes data/traces/<name>.jsonl and its meta file; the publish sink
sends each item to the run's Kafka input topic in the engine's message format. Author identities
are never stored, published or logged.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import pathlib
import platform
import signal
import sys
import time

import aiohttp

from .config import add_common_args, load_config, resolve, topic_name
from .sources import TASK_HINTS, make_source
from .sources.base import CERT_HINT, Counters, client_ssl_context
from .sources.pipeline import Pipeline
from .trace import check_name

CONNECTOR_VERSION = "0.2.0"
DRAIN_LIMIT_S = 5.0


class CaptureError(Exception):
    """A user-facing error: the message says what is wrong and how to fix it."""


def _write_json_atomic(path: pathlib.Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class RecordSink:
    """Writes the trace file (R-CAP-4): consecutive ids from 0, non-decreasing ts, one compact
    JSON line per kept item, flushed at least once per second and fsynced every 10 seconds."""

    def __init__(self, directory: pathlib.Path, name: str, source: str, overwrite: bool = False):
        self.dir = pathlib.Path(directory)
        self.name = check_name(name)
        self.source = source
        self.path = self.dir / f"{name}.jsonl"
        self.meta_path = self.dir / f"{name}.meta.json"
        self.partial_path = self.dir / f"{name}.meta.json.partial"
        existing = [p for p in (self.path, self.meta_path, self.partial_path) if p.exists()]
        if existing and not overwrite:
            raise CaptureError(f"trace '{name}' already exists ({existing[0]}); choose another --name or "
                               "add --overwrite to replace it")
        self.dir.mkdir(parents=True, exist_ok=True)
        for p in existing:
            p.unlink()
        self.fh = open(self.path, "w", encoding="utf-8")
        self.next_id = 0
        self.prev_ts: float | None = None
        self.last_flush = self.last_fsync = time.monotonic()

    def write(self, recv_ts: float, src_ts: float | None, text: str, lang: str | None) -> tuple[int, float]:
        ts = round(recv_ts, 3)
        if self.prev_ts is not None and ts < self.prev_ts:
            ts = self.prev_ts                         # a clock stepping backwards never decreases ts
        line = json.dumps({"id": self.next_id, "ts": ts, "src_ts": None if src_ts is None else round(src_ts, 3),
                           "text": text, "lang": lang, "src": self.source}, ensure_ascii=False,
                          separators=(",", ":"))
        self.fh.write(line + "\n")
        item_id = self.next_id
        self.next_id += 1
        self.prev_ts = ts
        return item_id, ts

    def tick(self) -> None:
        now = time.monotonic()
        if now - self.last_flush >= 1.0:
            self.fh.flush()
            self.last_flush = now
        if now - self.last_fsync >= 10.0:
            self.fh.flush()
            os.fsync(self.fh.fileno())
            self.last_fsync = now

    def close(self) -> str:
        if not self.fh.closed:
            self.fh.flush()
            os.fsync(self.fh.fileno())
            self.fh.close()
        h = hashlib.sha256()
        with open(self.path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def write_partial(self, meta: dict) -> None:
        _write_json_atomic(self.partial_path, meta)

    def write_final(self, meta: dict) -> None:
        _write_json_atomic(self.meta_path, meta)
        self.partial_path.unlink(missing_ok=True)

    def discard(self) -> None:
        if not self.fh.closed:
            self.fh.close()
        for p in (self.path, self.partial_path, self.meta_path):
            p.unlink(missing_ok=True)


class PublishSink:
    """Publishes kept items to the run's input topic in the engine's message format (R-CAP-5)."""

    def __init__(self, cfg: dict, run: str):
        self.bootstrap = cfg["kafka"]["bootstrap"]
        self.partitions = int(cfg["kafka"]["partitions"])
        self.topic = topic_name(cfg, run)
        self.sent = 0
        self.failures = 0
        self.producer = None
        self.parts: list[int] = []

    async def start(self) -> None:
        from .kafka_utils import ensure_topic, make_producer

        try:
            await ensure_topic(self.bootstrap, self.topic, self.partitions)
            self.producer = make_producer(self.bootstrap)
            await self.producer.start()
            self.parts = sorted(await self.producer.partitions_for(self.topic))
        except Exception as exc:  # noqa: BLE001 - re-raised with the fix
            raise CaptureError(f"cannot publish to Kafka at {self.bootstrap} ({exc}); start it with "
                               "`docker compose up -d` (or bash scripts/kafka_local.sh) and retry") from exc

    def _done(self, fut) -> None:
        if fut.cancelled() or fut.exception() is not None:
            self.failures += 1

    async def send(self, seq: int, item_id: int, text: str, ts: float, src_ts: float | None) -> None:
        fut = await self.producer.send(self.topic, {"type": "item", "seq": seq, "item_id": item_id, "text": text,
                                                    "event_ts": ts, "src_ts": src_ts}, key=str(seq).encode())
        fut.add_done_callback(self._done)
        self.sent += 1

    async def close(self, eos: bool) -> None:
        if self.producer is None:
            return
        try:
            await self.producer.flush()
            if eos:
                for p in self.parts:
                    await self.producer.send_and_wait(self.topic, {"type": "eos", "total": self.sent,
                                                                   "partitions": len(self.parts)}, partition=p)
        finally:
            await self.producer.stop()


class Capture:
    def __init__(self, cfg: dict, *, record: bool = True, publish: str | None = None, probe_s: float | None = None,
                 target_rate: float | None = None, eos: bool | None = None, overwrite: bool = False,
                 clock=time.time, out=None):
        self.cfg = cfg
        self.cap = cfg["capture"]
        self.record_on = record and probe_s is None
        self.publish_run = publish if probe_s is None else None
        self.probe_s = probe_s
        self.target_rate = target_rate
        self.duration_s = probe_s if probe_s is not None else self.cap["duration_s"]
        self.eos = (self.duration_s is not None) if eos is None else bool(eos)
        self.overwrite = overwrite
        self.clock = clock
        self.out = out or (lambda m: print(m, flush=True))
        self.counters = Counters()
        self.error: str | None = None
        self.exit_code = 0
        self.stop_reason: str | None = None
        self.record: RecordSink | None = None
        self.publish: PublishSink | None = None
        self._seq = 0
        self._prev_ts: float | None = None
        self._bin = None
        self._bin_count = 0
        self._peak_bin = 0
        self._first_ts: float | None = None
        self._signals = 0
        self._last_qfull_warn = -1e9

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        cap = self.cap
        if self.probe_s is not None:
            if self.probe_s <= 0:
                raise CaptureError("--probe needs a positive number of seconds, e.g. --probe 60")
            return
        if self.record_on and not cap["name"]:
            raise CaptureError("recording needs a trace name: add --name NAME (e.g. --name bsky-eval), "
                               "or --no-record together with --publish RUN_NAME")
        if not self.record_on and not self.publish_run:
            raise CaptureError("nothing to do: give --name NAME to record, --publish RUN_NAME to feed an engine, "
                               "or --probe SECONDS to measure the stream")
        if cap["keep_fraction"] is None:
            raise CaptureError("--keep-fraction is required to record or publish (there is no default: a wrong "
                               "value floods the machine or yields an empty trace). Measure the stream first: "
                               f"python -m slosh.capture --source {cap['source']} --probe 60 --target-rate 1.5")
        if self.duration_s is not None and self.duration_s <= 0:
            raise CaptureError("--duration-s must be positive")

    # --------------------------------------------------------------- meta data
    def meta(self, final: bool, sha: str | None = None) -> dict:
        cap, ds = self.cap, self.cfg["dataset"]
        now = self.clock()
        dur = max(now - self.started, 0.0)
        kept = self.counters.kept
        m = {
            "schema_version": 1, "name": cap["name"], "source": cap["source"],
            "connector_version": CONNECTOR_VERSION,
            "started_epoch": round(self.started, 3), "ended_epoch": round(now, 3) if final else None,
            "duration_s": round(dur, 3), "endpoint": self.source.endpoint,
            "task_hint": TASK_HINTS[cap["source"]],
            "filters": {"langs": list(cap["langs"]), "accept_missing_lang": bool(cap["accept_missing_lang"]),
                        "min_chars": int(cap["min_chars"]), "min_words": int(cap["min_words"]),
                        "exclude_replies": bool(cap["exclude_replies"]), "max_chars": int(ds["max_chars"])},
            "sampler": {"kind": "blake2b-64", "keep_fraction": cap["keep_fraction"]},
            "counts": self.counters.as_dict(),
            "reconnects": self.source.reconnects,
            "gaps": self.source.gaps(),
            "rate": {"mean_per_s": round(kept / dur, 4) if dur > 0 else 0.0,
                     "peak_10s_per_s": round(max(self._peak_bin, self._bin_count) / 10.0, 3)},
            "user_agent_set": bool(str(cap["user_agent"]).strip()),
            "python": platform.python_version(), "platform": platform.platform(),
        }
        if cap["source"] == "wikipedia":
            w = cap["wikipedia"]
            m["filters"].update({"wiki": w["wiki"], "namespaces": list(w["namespaces"]),
                                 "include_bots": bool(w["include_bots"]), "include_types": list(w["include_types"])})
        if not final:
            m["pending"] = self.queue.qsize()        # seen but not yet processed when this was written
        if sha:
            m["file_sha256"] = sha
        return m

    # --------------------------------------------------------------- tasks
    async def _reader(self) -> None:
        async for ev in self.source.events():
            recv = self.clock()
            try:
                self.queue.put_nowait((recv, ev))
            except asyncio.QueueFull:
                self.counters.drop("queue_full")
                if time.monotonic() - self._last_qfull_warn >= 60:
                    self._last_qfull_warn = time.monotonic()
                    self.out(f"[capture] WARNING queue full ({self.queue.maxsize}): dropping events "
                             f"({self.counters.dropped['queue_full']} so far)")

    async def _processor(self) -> None:
        while True:
            recv, ev = await self.queue.get()
            try:
                await self._handle(recv, ev)
            finally:
                self.queue.task_done()

    async def _handle(self, recv: float, ev) -> None:
        text = self.pipeline.accept(ev)
        if text is None:
            return
        self._kept_times.append(time.monotonic())
        if self.probe_s is not None:
            return
        if self.record is not None:
            item_id, ts = self.record.write(recv, ev.src_ts, text, ev.lang)
            seq = item_id
        else:
            ts = round(recv, 3) if self._prev_ts is None else max(self._prev_ts, round(recv, 3))
            item_id, seq = -1, self._seq
            self._seq += 1
        self._prev_ts = ts
        if self._first_ts is None:
            self._first_ts = ts
        b = int((ts - self._first_ts) // 10)
        if b != self._bin:
            self._peak_bin = max(self._peak_bin, self._bin_count)
            self._bin, self._bin_count = b, 0
        self._bin_count += 1
        if self.publish is not None:
            await self.publish.send(seq, item_id, text, ts, None if ev.src_ts is None else round(ev.src_ts, 3))

    def _status(self, elapsed: float) -> None:
        now = time.monotonic()
        seen_rate = (self.counters.seen - self._last_seen) / max(now - self._last_status, 1e-9)
        self._last_seen, self._last_status = self.counters.seen, now
        while self._kept_times and self._kept_times[0] < now - 10:
            self._kept_times.popleft()
        drops = ", ".join(f"{r}={n}" for r, n in self.counters.top_drops(3)) or "none"
        self.out(f"[capture] {elapsed:7.0f}s  in {seen_rate:7.1f}/s  kept {len(self._kept_times) / 10:6.2f}/s  "
                 f"total {self.counters.kept}  queue {self.queue.qsize()}  reconnects {self.source.reconnects}  "
                 f"drops: {drops}")

    def _no_event_message(self) -> str:
        cap = self.cap
        ep = self.source.endpoint
        msg = (f"no event received from {ep} within {cap['first_event_timeout_s']} s. "
               f"Check the network: curl -sSI https://{ep}/ (or: nc -vz {ep} 443)")
        if cap["source"] == "bluesky":
            hosts = list(cap["bluesky"]["hosts"])
            others = [h for h in hosts if ep not in h] or hosts
            msg += (f". Alternative Jetstream hosts: {', '.join(others)}; e.g. "
                    f"--set capture.bluesky.hosts=[{','.join(others)}]")
        else:
            msg += f". Endpoint URL: {cap['wikipedia']['url']}"
        err = getattr(self.source, "last_error", None)
        if err:
            msg += f". Last error: {err}"
        if err and "certificate" in err.lower() and CERT_HINT not in err:
            msg += f". {CERT_HINT}"
        return msg

    async def _housekeeping(self) -> None:
        last_partial = -1e9
        next_status = 10.0
        while True:
            await asyncio.sleep(0.25)
            elapsed = time.monotonic() - self._t_start
            if self.record is not None:
                try:
                    self.record.tick()
                    if elapsed - last_partial >= 30.0:
                        last_partial = elapsed
                        self.record.write_partial(self.meta(final=False))
                except OSError as exc:
                    self._fail(f"cannot write {self.record.path}: {exc}")
                    return
            if elapsed >= next_status:
                next_status += 10.0
                self._status(elapsed)
            if self.counters.seen == 0 and elapsed >= float(self.cap["first_event_timeout_s"]):
                self.exit_code = 2
                self.error = self._no_event_message()
                self._stop("no events")
                return
            if self.duration_s is not None and elapsed >= float(self.duration_s):
                self._stop("duration")
                return

    def _fail(self, msg: str) -> None:
        self.error = msg
        self.exit_code = 1
        self._stop("error")

    def _stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
            self.stopped.set()

    def _on_signal(self) -> None:
        self._signals += 1
        if self._signals >= 2:
            os._exit(130)
        self.out("[capture] stopping (press Ctrl+C again to quit immediately)")
        self._stop("signal")

    # --------------------------------------------------------------- main
    async def run(self) -> int:
        self.validate()
        cap = self.cap
        self.started = self.clock()
        self._t_start = time.monotonic()
        self._last_status, self._last_seen = self._t_start, 0
        self._kept_times: collections.deque = collections.deque()
        self.stopped = asyncio.Event()
        self.queue = asyncio.Queue(maxsize=int(cap["queue_size"]))
        self.pipeline = Pipeline(cap, int(self.cfg["dataset"]["max_chars"]), self.counters,
                                 sample=self.probe_s is None)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._on_signal)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        connector = aiohttp.TCPConnector(ssl=client_ssl_context())
        async with aiohttp.ClientSession(connector=connector) as session:
            try:
                self.source = make_source(self.cfg, session, self.counters,
                                          log=lambda m: self.out(m))
            except ValueError as exc:
                raise CaptureError(str(exc)) from exc
            if self.record_on:
                self.record = RecordSink(resolve(self.cfg["dataset"]["trace"]["dir"]), cap["name"], cap["source"],
                                         self.overwrite)
                self.record.write_partial(self.meta(final=False))
            if self.publish_run:
                self.publish = PublishSink(self.cfg, self.publish_run)
                try:
                    await self.publish.start()
                except CaptureError:
                    if self.record is not None:
                        self.record.discard()
                    raise
            what = []
            if self.record:
                what.append(f"recording to {self.record.path}")
            if self.publish:
                what.append(f"publishing to {self.publish.topic}")
            if self.probe_s is not None:
                what.append(f"probing for {self.probe_s:g} s (sampling off, nothing stored)")
            self.out(f"[capture] source={cap['source']} endpoint={self.source.endpoint} "
                     f"keep_fraction={cap['keep_fraction']} " + "; ".join(what) +
                     (f"; stops after {self.duration_s:g} s" if self.duration_s else "; Ctrl+C to stop"))
            reader = asyncio.create_task(self._reader())
            processor = asyncio.create_task(self._processor())
            house = asyncio.create_task(self._housekeeping())

            def crashed(task: asyncio.Task) -> None:
                if not task.cancelled() and task.exception() is not None:
                    exc = task.exception()
                    if isinstance(exc, OSError) and self.record is not None:
                        self._fail(f"cannot write {self.record.path}: {exc}")
                    else:
                        self._fail(f"{type(exc).__name__}: {exc}")

            for t in (reader, processor, house):
                t.add_done_callback(crashed)
            await self.stopped.wait()
            # shutdown: stop reading, drain the queue for at most 5 s, then close the sinks
            reader.cancel()
            house.cancel()
            await asyncio.gather(reader, house, return_exceptions=True)
            if not processor.done():
                try:
                    await asyncio.wait_for(self.queue.join(), DRAIN_LIMIT_S)
                except asyncio.TimeoutError:
                    pass
            processor.cancel()
            await asyncio.gather(processor, return_exceptions=True)
            while not self.queue.empty():                      # not drained in time: lost events
                self.queue.get_nowait()
                self.counters.drop("queue_full")
            await self._close_sinks()
        if self.probe_s is not None:
            self._probe_report()
        if self.error:
            print(f"[capture] error: {self.error}", file=sys.stderr, flush=True)
        return self.exit_code

    async def _close_sinks(self) -> None:
        if self.publish is not None:
            try:
                await self.publish.close(self.eos)
                self.out(f"[capture] published {self.publish.sent} items to {self.publish.topic}"
                         + (" and an end-of-stream marker per partition" if self.eos else "")
                         + (f"; {self.publish.failures} sends FAILED" if self.publish.failures else ""))
            except Exception as exc:  # noqa: BLE001
                self.error = (self.error or "") + f" closing the Kafka producer failed: {exc}"
                self.exit_code = self.exit_code or 1
        if self.record is not None:
            if self.exit_code == 2 and self.record.next_id == 0:
                self.record.discard()                             # nothing was received: leave no empty trace
                return
            try:
                sha = self.record.close()
                self.record.write_final(self.meta(final=True, sha=sha))
                c = self.counters
                self.out(f"[capture] trace {self.record.path}: {c.kept} items, {c.seen} seen, "
                         f"{self.source.reconnects} reconnects, {len(self.source.gaps())} gaps, sha256 {sha[:12]}...")
            except OSError as exc:
                self.error = (self.error or "") + f" finalising the trace failed: {exc}"
                self.exit_code = self.exit_code or 1

    def _probe_report(self) -> None:
        c = self.counters
        elapsed = max(time.monotonic() - self._t_start, 1e-9)
        seen_rate, passed_rate = c.seen / elapsed, c.kept / elapsed
        self.probe_result = {"elapsed_s": elapsed, "seen_per_s": seen_rate, "passed_per_s": passed_rate,
                             "suggested_keep_fraction": None}
        self.out(f"[probe] {elapsed:.0f} s: seen {c.seen} ({seen_rate:.2f}/s), passed the filters {c.kept} "
                 f"({passed_rate:.3f}/s)")
        for reason, n in c.as_dict()["dropped"].items():
            if reason != "sampled_out":
                self.out(f"[probe]   dropped {reason:<14} {n}")
        if self.target_rate:
            if passed_rate <= 0:
                self.out("[probe] WARNING nothing passed the filters; cannot suggest keep_fraction")
                return
            kf = float(f"{min(1.0, self.target_rate / passed_rate):.3g}")
            self.probe_result["suggested_keep_fraction"] = kf
            self.out(f"[probe] suggested keep_fraction = {kf:.3g}  (target {self.target_rate:g} items/s)")
            if passed_rate < self.target_rate:
                self.out(f"[probe] WARNING the stream passes only {passed_rate:.3f} items/s, below the target "
                         f"{self.target_rate:g}; even keep_fraction 1 will not reach it")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Record and/or publish a public text stream (Bluesky or Wikipedia).")
    add_common_args(ap)
    ap.add_argument("--source", choices=("bluesky", "wikipedia"), help="capture.source")
    ap.add_argument("--name", help="trace name to record (capture.name): data/traces/<name>.jsonl")
    ap.add_argument("--duration-s", type=float, help="stop after this many seconds (capture.duration_s)")
    ap.add_argument("--keep-fraction", type=float, help="hash-based thinning in (0, 1] (capture.keep_fraction)")
    ap.add_argument("--probe", type=float, metavar="SECONDS", help="measure rates without sampling or storing")
    ap.add_argument("--target-rate", type=float, metavar="R", help="with --probe: suggest keep_fraction for R items/s")
    ap.add_argument("--publish", metavar="RUN_NAME", help="publish kept items to the input topic of this run")
    ap.add_argument("--no-record", action="store_true", help="do not write a trace (use with --publish)")
    ap.add_argument("--eos", action=argparse.BooleanOptionalAction, default=None,
                    help="send end-of-stream markers when publishing ends (default: on if --duration-s is given)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing trace of the same name")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    overrides = list(args.overrides)
    for flag, key in (("source", "capture.source"), ("name", "capture.name"), ("duration_s", "capture.duration_s"),
                      ("keep_fraction", "capture.keep_fraction")):
        value = getattr(args, flag)
        if value is not None:
            overrides.append(f"{key}={value}")
    try:
        cfg = load_config(args.config, overrides, check_files=False)
        cap = Capture(cfg, record=not args.no_record, publish=args.publish, probe_s=args.probe,
                      target_rate=args.target_rate, eos=args.eos, overwrite=args.overwrite)
        code = asyncio.run(cap.run())
    except (CaptureError, ValueError, KeyError) as exc:
        print(f"[capture] error: {exc}", file=sys.stderr, flush=True)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
