"""Bluesky Jetstream adapter (R-BSKY-1..3, R-SRC-3, R-SRC-4).

Connects to wss://<host>/subscribe?wantedCollections=<collection> (plus &cursor=<microseconds>
when resuming) and yields one RawEvent per newly created post. Every inbound frame increments
counters.seen; frames that are not new posts of the configured collection (identity and
account events, updates, deletes, other collections, binary frames, undecodable JSON) are
counted as not_post. The schema observed on the live service is documented in docs/sources.md.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import AsyncIterator, Awaitable, Callable

import aiohttp
from yarl import URL

from .base import CERT_HINT, Backoff, Counters, GapTracker, RawEvent, stderr_log

MAX_MSG_SIZE = 4 * 2**20
HEARTBEAT_S = 30.0
_HOST = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?(?::\d{1,5})?$")


def _base_url(host: str) -> str:
    """'jetstream2.us-east.bsky.network' -> 'wss://jetstream2.us-east.bsky.network'. A full
    ws:// or wss:// URL is accepted as given (tests point the adapter at a local fake server)."""
    host = str(host).strip()
    if "://" in host:
        url = URL(host)
        if url.scheme not in ("ws", "wss") or not url.host:
            raise ValueError(f"capture.bluesky.hosts: {host!r} is not a ws:// or wss:// URL; "
                             "use a host name such as jetstream2.us-east.bsky.network")
        return host.rstrip("/")
    if not _HOST.match(host):
        raise ValueError(f"capture.bluesky.hosts: {host!r} is not a host name; "
                         "use e.g. --set capture.bluesky.hosts=[jetstream2.us-east.bsky.network]")
    return f"wss://{host}"


class BlueskySource:
    name = "bluesky"

    def __init__(self, session: aiohttp.ClientSession, hosts: list[str], *, counters: Counters,
                 collection: str = "app.bsky.feed.post", user_agent: str = "slosh-research",
                 rewind_s: float = 5.0, stall_timeout_s: float = 30.0, gap_silence_s: float = 5.0,
                 backoff_initial_s: float = 1.0, backoff_max_s: float = 60.0,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 clock: Callable[[], float] = time.time, rng: random.Random | None = None,
                 log: Callable[[str], None] = stderr_log):
        if not hosts:
            raise ValueError("capture.bluesky.hosts is empty; list at least one Jetstream host")
        self.session = session
        self.bases = [_base_url(h) for h in hosts]
        if not collection or "/" in collection or "&" in collection:
            raise ValueError(f"capture.bluesky.collection {collection!r} is not a collection NSID "
                             "such as app.bsky.feed.post")
        self.collection = collection
        self.counters = counters
        self.user_agent = user_agent
        self.rewind_s = float(rewind_s)
        self.stall_timeout_s = float(stall_timeout_s)
        self.backoff = Backoff(backoff_initial_s, backoff_max_s, rng)
        self.sleep, self.clock, self.log = sleep, clock, log
        self.reconnects = 0
        self.endpoint = URL(self.bases[0]).host or ""
        self.last_time_us: int | None = None
        self.last_error: str | None = None
        self.connect_urls: list[str] = []   # every URL connected to (for diagnostics and tests)
        self._gaps = GapTracker(gap_silence_s)
        self._host = 0

    def gaps(self) -> list[dict]:
        return list(self._gaps.items)

    def url(self, base: str, cursor: int | None) -> str:
        url = f"{base}/subscribe?wantedCollections={self.collection}"
        if cursor is not None:
            url += f"&cursor={cursor}"
        return url

    def parse(self, data: str) -> RawEvent | None:
        """Turn one text frame into a RawEvent, or count it as not_post and return None."""
        try:
            frame = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.counters.drop("not_post")
            return None
        if not isinstance(frame, dict):
            self.counters.drop("not_post")
            return None
        t_us = frame.get("time_us")
        if isinstance(t_us, int) and not isinstance(t_us, bool):
            self.last_time_us = t_us if self.last_time_us is None else max(self.last_time_us, t_us)
        commit = frame.get("commit")
        if (frame.get("kind") != "commit" or not isinstance(commit, dict)
                or commit.get("operation") != "create" or commit.get("collection") != self.collection):
            self.counters.drop("not_post")
            return None
        record = commit.get("record")
        did, rkey = frame.get("did"), commit.get("rkey")
        if not isinstance(record, dict) or not isinstance(did, str) or not isinstance(rkey, str):
            self.counters.drop("not_post")
            return None
        text = record.get("text")
        langs = record.get("langs")
        lang = langs[0] if isinstance(langs, list) and langs and isinstance(langs[0], str) else None
        return RawEvent(text=text if isinstance(text, str) else "", lang=lang,
                        src_ts=t_us / 1e6 if isinstance(t_us, (int, float)) else None,
                        key=f"{did}/{rkey}", is_reply="reply" in record)

    async def events(self) -> AsyncIterator[RawEvent]:
        host_failures = 0
        first = True
        while True:
            base = self.bases[self._host]
            cursor = None
            if self.last_time_us is not None:
                cursor = int(self.last_time_us - self.rewind_s * 1e6)
            url = self.url(base, cursor)
            if not first:
                self.reconnects += 1
            first = False
            got_frame = False
            connected_at = None
            err = "closed by server"
            try:
                async with self.session.ws_connect(url, heartbeat=HEARTBEAT_S, max_msg_size=MAX_MSG_SIZE,
                                                   headers={"User-Agent": self.user_agent}, compress=0,
                                                   autoclose=True, autoping=True) as ws:
                    connected_at = self.clock()
                    self.endpoint = URL(base).host or base
                    self.connect_urls.append(url)
                    self._gaps.connected(cursor is not None)
                    while True:
                        try:
                            msg = await ws.receive(timeout=self.stall_timeout_s)
                        except (asyncio.TimeoutError, TimeoutError):
                            err = f"no frame for {self.stall_timeout_s:g}s (stall)"
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            now = self.clock()
                            self.counters.seen += 1
                            self._gaps.event(now)
                            got_frame = True
                            ev = self.parse(msg.data)
                            if ev is not None:
                                yield ev
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            self.counters.seen += 1
                            self.counters.drop("not_post")
                            self._gaps.event(self.clock())
                            got_frame = True
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            exc = ws.exception() or msg.data
                            if "size" in str(exc).lower():   # a frame above max_msg_size: counted, not fatal
                                self.counters.seen += 1
                                self.counters.drop("not_post")
                            err = f"websocket error: {exc}"
                            break
                        else:                                # CLOSE, CLOSING, CLOSED
                            err = f"closed by server ({msg.type.name.lower()})"
                            break
            except asyncio.CancelledError:
                raise
            except aiohttp.ClientConnectorCertificateError as exc:
                err = f"{exc} -- {CERT_HINT}"
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
                err = f"{type(exc).__name__}: {exc}"
            self.last_error = err
            now = self.clock()
            self._gaps.disconnected(now)
            if got_frame and connected_at is not None and now - connected_at >= Backoff.RESET_AFTER_S:
                self.backoff.reset()
            host_failures = 1 if got_frame else host_failures + 1
            if host_failures >= 3 and len(self.bases) > 1:
                self._host = (self._host + 1) % len(self.bases)
                host_failures = 0
                self.log(f"[bluesky] three consecutive failures; switching to {URL(self.bases[self._host]).host}")
            delay = self.backoff.next_delay()
            self.log(f"[bluesky] disconnected from {URL(base).host} ({err}); reconnecting in {delay:.1f}s")
            await self.sleep(delay)
