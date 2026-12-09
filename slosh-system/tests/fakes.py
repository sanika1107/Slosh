"""TEST ONLY: fake stream servers and synthetic traces for the automated tests.

Nothing here is ever used to produce reported results (ground rule G1). Every text is an
invented sentence assembled from fixed word lists; no real post is used or stored.

* FakeJetstream  - aiohttp WebSocket endpoint /subscribe that emits synthetic frames in the
                   schema observed on the live Jetstream service (docs/sources.md); honours
                   ?cursor=, can drop connections, refuse connections, or stall on command.
* FakeSSE        - aiohttp endpoint that streams Server-Sent Events in the Wikimedia
                   recent-change schema; can split events across arbitrary chunk boundaries,
                   send heartbeat comments and record the Last-Event-ID it receives.
* ServerThread   - runs either app in a background thread (for tests that start subprocesses).
* write_trace    - writes a synthetic trace file (and optionally its meta file).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import random
import threading
import time

from aiohttp import web

SUBJECTS = ["The home team", "Our city council", "A new phone", "The research group", "My neighbour's cat",
            "The film festival", "The weather service", "A small startup", "The orchestra", "The chess club"]
VERBS = ["announced", "celebrated", "postponed", "reviewed", "discussed", "launched", "questioned", "finished"]
OBJECTS = ["the final match", "a new budget plan", "its battery update", "a study on sleep", "the morning walk",
           "an award ceremony", "the storm warning", "a funding round", "the spring concert", "a long tournament"]


def sentence(i: int, salt: str = "") -> str:
    """An invented sentence, deterministic in i (never a real post)."""
    r = random.Random(f"{salt}:{i}")
    return f"{r.choice(SUBJECTS)} {r.choice(VERBS)} {r.choice(OBJECTS)} today, item {i}"


def fake_did(i: int) -> str:
    return "did:plc:" + hashlib.sha256(f"author{i}".encode()).hexdigest()[:24]


# ----------------------------------------------------------------------------- Jetstream frames
def post_frame(i: int, time_us: int, text: str | None = None, lang: str | list | None = "en",
               reply: bool = False, collection: str = "app.bsky.feed.post", did: str | None = None,
               rkey: str | None = None) -> dict:
    record = {"$type": collection, "createdAt": "2026-11-21T10:00:00.000Z",
              "text": sentence(i) if text is None else text}
    if isinstance(lang, list):
        record["langs"] = lang
    elif lang is not None:
        record["langs"] = [lang]
    if reply:
        record["reply"] = {"parent": {"cid": "x", "uri": "at://x"}, "root": {"cid": "x", "uri": "at://x"}}
    return {"did": did or fake_did(i % 997), "time_us": time_us, "cursor": time_us, "kind": "commit",
            "commit": {"rev": f"rev{i}", "operation": "create", "collection": collection,
                       "rkey": rkey or f"3k{i:011d}", "record": record, "cid": f"cid{i}"}}


def other_frame(kind: str, i: int, time_us: int) -> dict:
    did = fake_did(i)
    if kind in ("delete", "update"):
        commit = {"rev": f"rev{i}", "operation": kind, "collection": "app.bsky.feed.post", "rkey": f"3k{i:011d}"}
        if kind == "update":
            commit["record"] = {"$type": "app.bsky.feed.post", "text": sentence(i), "langs": ["en"]}
        return {"did": did, "time_us": time_us, "cursor": time_us, "kind": "commit", "commit": commit}
    if kind == "identity":
        return {"did": did, "time_us": time_us, "cursor": time_us, "kind": "identity",
                "identity": {"did": did, "seq": i, "time": "2026-11-21T10:00:00Z"}}
    if kind == "account":
        return {"did": did, "time_us": time_us, "cursor": time_us, "kind": "account",
                "account": {"active": True, "did": did, "seq": i, "status": "active", "time": "2026-11-21T10:00:00Z"}}
    if kind == "other_collection":
        return post_frame(i, time_us, collection="app.bsky.feed.like")
    raise ValueError(kind)


class FakeJetstream:
    """Synthetic Jetstream. Frames are generated at `rate` per second while at least one client
    is connected (or always, with `always_on`); each frame has time_us = 1e6 * its creation time
    (from `clock`). A client connecting with ?cursor=T first receives every past frame with
    time_us >= T, then the live frames. `script` (a list of str/bytes frames) is sent first on
    every connection."""

    def __init__(self, rate: float = 50.0, script: list | None = None, mix: bool = False,
                 max_frames: int | None = None, clock=time.time):
        self.rate = float(rate)
        self.script = list(script or [])
        self.mix = mix
        self.max_frames = max_frames
        self.clock = clock
        self.history: list[tuple[int, str]] = []
        self.clients: list[tuple[web.WebSocketResponse, asyncio.Queue]] = []
        self.connections: list[dict] = []       # query and headers of each accepted connection
        self.refuse = 0                         # refuse the next N connections with HTTP 503
        self.attempts = 0
        self.stall = False                      # accept but send nothing
        self.sent = 0
        self._gen: asyncio.Task | None = None
        self._n = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/subscribe", self.handler)
        app.on_startup.append(self._start)
        app.on_cleanup.append(self._stop)
        return app

    async def _start(self, app):
        self._gen = asyncio.create_task(self._generate())

    async def _stop(self, app):
        if self._gen:
            self._gen.cancel()
        for ws, _ in list(self.clients):
            await ws.close()

    def _frame(self, i: int, t_us: int) -> str:
        if self.mix and i % 10 == 9:
            kind = ("identity", "account", "delete", "update", "other_collection")[(i // 10) % 5]
            return json.dumps(other_frame(kind, i, t_us))
        lang = ("en", "en-US", "de", None)[i % 4] if self.mix else "en"
        return json.dumps(post_frame(i, t_us, lang=lang, reply=self.mix and i % 7 == 0))

    async def _generate(self):
        last = time.monotonic()
        acc = 0.0
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            acc += (now - last) * self.rate
            last = now
            if self.stall or not self.clients:
                acc = min(acc, 1.0)
                continue
            while acc >= 1.0:
                acc -= 1.0
                if self.max_frames is not None and self._n >= self.max_frames:
                    break
                t_us = int(self.clock() * 1e6) + self._n          # strictly increasing
                frame = self._frame(self._n, t_us)
                self._n += 1
                self.history.append((t_us, frame))
                for _, q in list(self.clients):
                    q.put_nowait((t_us, frame))

    async def handler(self, request: web.Request):
        self.attempts += 1
        if self.refuse > 0:
            self.refuse -= 1
            return web.Response(status=503, text="unavailable")
        ws = web.WebSocketResponse(max_msg_size=8 * 2**20)
        await ws.prepare(request)
        self.connections.append({"query": dict(request.query), "headers": dict(request.headers)})
        q: asyncio.Queue = asyncio.Queue()
        self.clients.append((ws, q))

        async def watch_close():          # wake the sender when the client goes away
            async for _ in ws:
                pass
            q.put_nowait(None)

        watcher = asyncio.create_task(watch_close())
        try:
            for item in self.script:
                if isinstance(item, bytes):
                    await ws.send_bytes(item)
                else:
                    await ws.send_str(item)
                self.sent += 1
            last_sent = -1
            cursor = request.query.get("cursor")
            if cursor is not None:
                for t_us, frame in list(self.history):
                    if t_us >= int(cursor):
                        await ws.send_str(frame)
                        self.sent += 1
                        last_sent = t_us
            while not ws.closed:
                item = await q.get()
                if item is None:
                    break
                t_us, frame = item
                if t_us <= last_sent:
                    continue
                await ws.send_str(frame)
                self.sent += 1
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            watcher.cancel()
            self.clients = [c for c in self.clients if c[0] is not ws]
            if not ws.closed:
                await ws.close()
        return ws

    async def drop(self) -> None:
        """Close every open connection (as a network outage or server restart would)."""
        for ws, q in list(self.clients):
            q.put_nowait(None)
            await ws.close()


# ----------------------------------------------------------------------------- Wikimedia SSE
def wiki_event(i: int, *, type_: str = "edit", wiki: str = "enwiki", namespace: int = 0, bot: bool = False,
               comment: str | None = None, with_meta_id: bool = True) -> dict:
    e = {"$schema": "/mediawiki/recentchange/1.0.0", "id": 1000 + i, "type": type_, "namespace": namespace,
         "title": f"Synthetic article {i}", "comment": f"copyedit of section {i}" if comment is None else comment,
         "timestamp": 1790000000 + i, "user": f"SyntheticEditor{i}", "bot": bot, "minor": False,
         "length": {"old": 100, "new": 110}, "revision": {"old": 5000 + i, "new": 6000 + i},
         "server_name": "en.wikipedia.org", "wiki": wiki, "parsedcomment": "x"}
    if with_meta_id:
        e["meta"] = {"id": f"00000000-0000-0000-0000-{i:012d}", "stream": "mediawiki.recentchange",
                     "domain": "en.wikipedia.org", "dt": "2026-11-21T10:00:00Z"}
    return e


def sse_bytes(events: list[dict], eol: str = "\n", with_ids: bool = True, heartbeat_every: int = 0) -> bytes:
    """Encode events in the SSE wire format used by EventStreams."""
    out = []
    for k, e in enumerate(events):
        if heartbeat_every and k % heartbeat_every == 0:
            out.append(":ok" + eol)
        out.append("event: message" + eol)
        if with_ids:
            out.append("id: " + json.dumps([{"topic": "eqiad.mediawiki.recentchange", "partition": 0,
                                             "offset": k}]) + eol)
        out.append("data: " + json.dumps(e, ensure_ascii=False) + eol)
        out.append(eol)
    return "".join(out).encode("utf-8")


class FakeSSE:
    """Streams `events` as SSE, in chunks of `chunk` bytes, then either closes (`close_after`
    events per connection) or keeps sending heartbeat comments. Records request headers."""

    def __init__(self, events: list[dict], chunk: int = 4096, close_after: int | None = None,
                 rate: float | None = None, heartbeat_s: float = 0.2):
        self.events = events
        self.chunk = chunk
        self.close_after = close_after
        self.rate = rate
        self.heartbeat_s = heartbeat_s
        self.requests: list[dict] = []
        self.pos = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/v2/stream/recentchange", self.handler)
        return app

    async def handler(self, request: web.Request):
        self.requests.append(dict(request.headers))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await resp.prepare(request)
        last = request.headers.get("Last-Event-ID")
        start = self.pos
        if last:
            start = json.loads(last)[0]["offset"] + 1
        n = 0
        try:
            for k in range(start, len(self.events)):
                if self.close_after is not None and n >= self.close_after:
                    return resp
                raw = sse_bytes([self.events[k]])
                raw = raw.replace(b'"offset": 0', f'"offset": {k}'.encode())
                for j in range(0, len(raw), self.chunk):
                    await resp.write(raw[j:j + self.chunk])
                self.pos = k + 1
                n += 1
                if self.rate:
                    await asyncio.sleep(1.0 / self.rate)
            while True:
                await asyncio.sleep(self.heartbeat_s)
                await resp.write(b":heartbeat\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp


# ----------------------------------------------------------------------------- server thread
class ServerThread:
    """Run an aiohttp app on 127.0.0.1 in a background thread."""

    def __init__(self, app: web.Application):
        self.app = app
        self.loop = asyncio.new_event_loop()
        self.port: int | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.runner = web.AppRunner(self.app)
        self.loop.run_until_complete(self.runner.setup())
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        self.loop.run_until_complete(site.start())
        self.port = site._server.sockets[0].getsockname()[1]
        self._ready.set()
        self.loop.run_forever()

    def __enter__(self) -> "ServerThread":
        self._thread.start()
        self._ready.wait(10)
        return self

    def call(self, coro_fn, *args):
        return asyncio.run_coroutine_threadsafe(coro_fn(*args), self.loop).result(10)

    def __exit__(self, *exc):
        async def _down():
            await self.runner.cleanup()
        try:
            asyncio.run_coroutine_threadsafe(_down(), self.loop).result(10)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(10)


async def start_app(app: web.Application) -> tuple[web.AppRunner, int]:
    """Start an app inside the current event loop; returns (runner, port)."""
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


# ----------------------------------------------------------------------------- synthetic traces
def write_trace(directory, name: str, offsets: list[float], texts: list[str] | None = None, t0: float = 1790000000.0,
                gaps: list[tuple[float, float]] | None = None, meta: str = "final", src: str = "bluesky",
                extra_meta: dict | None = None) -> pathlib.Path:
    """Write <dir>/<name>.jsonl with the given offsets (seconds from the first item) and, unless
    meta == "none", a meta file ("final" -> .meta.json with file_sha256, "partial" ->
    .meta.json.partial without it)."""
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    texts = texts or [f"{sentence(i, name)} ({name})" for i in range(len(offsets))]
    path = d / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for i, (off, text) in enumerate(zip(offsets, texts)):
            fh.write(json.dumps({"id": i, "ts": round(t0 + off, 3), "src_ts": round(t0 + off - 0.01, 3),
                                 "text": text, "lang": "en", "src": src}, ensure_ascii=False,
                                separators=(",", ":")) + "\n")
    if meta != "none":
        m = {"schema_version": 1, "name": name, "source": src, "connector_version": "test",
             "started_epoch": t0, "ended_epoch": t0 + (offsets[-1] if offsets else 0),
             "duration_s": offsets[-1] if offsets else 0, "task_hint": "bluesky_topic",
             "gaps": [{"start_ts": t0 + a, "end_ts": t0 + b, "resumed_with_cursor": True} for a, b in (gaps or [])],
             "counts": {"seen": len(offsets), "kept": len(offsets), "dropped": {}}}
        m.update(extra_meta or {})
        if meta == "final":
            m["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            (d / f"{name}.meta.json").write_text(json.dumps(m))
        else:
            (d / f"{name}.meta.json.partial").write_text(json.dumps(m))
    return path


def trace_setup(tmp, n_eval: int = 400, n_warm: int = 400, eval_offsets: list[float] | None = None,
                warm_ref: bool = True, eval_name: str = "evalA", warm_name: str = "warmA",
                task: str = "bluesky_topic", ref_model: str = "qwen2.5:3b", eval_texts: list[str] | None = None,
                warm_texts: list[str] | None = None) -> list[str]:
    """Synthetic evaluation and warm-up recordings (and, with warm_ref, a reference cache for the
    warm-up recording with labels i % 5) under tmp; returns the matching --set overrides."""
    from slosh.config import tag

    tmp = pathlib.Path(tmp)
    traces, cache = tmp / "traces", tmp / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    offs = eval_offsets if eval_offsets is not None else [i * 0.5 for i in range(n_eval)]
    write_trace(traces, eval_name, offs, texts=eval_texts)
    write_trace(traces, warm_name, [i * 0.5 for i in range(n_warm)], t0=1789990000.0, texts=warm_texts)
    if warm_ref:
        path = cache / f"reference_{task}_{tag(ref_model)}_{tag(warm_name)}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for i in range(n_warm):
                fh.write(json.dumps({"item_id": i, "y": i % 5, "conf": 0.9, "ok": True}) + "\n")
    return [f"dataset.task={task}", "dataset.source=trace", f"dataset.trace.dir={traces}",
            f"dataset.trace.eval={eval_name}", f"dataset.trace.warmup={warm_name}", f"dataset.cache_dir={cache}",
            f"models.tier3.model={ref_model}", "dataset.warmup_items=1500"]
