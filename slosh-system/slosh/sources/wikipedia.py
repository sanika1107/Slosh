"""Wikimedia EventStreams recent-changes adapter (R-WIKI-1..3, R-SRC-3, R-SRC-4).

Reads the Server-Sent-Events stream with aiohttp and yields one RawEvent per edit summary of
the configured wiki, namespaces and change types. Every dispatched SSE event increments
counters.seen; events outside the filters (other types, wikis, namespaces, bot edits when bots
are excluded) and undecodable JSON are counted as not_post. Reconnections send Last-Event-ID so
the service replays what was missed.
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

PLACEHOLDER_CONTACT = "you@example.com"
_EOL = re.compile(rb"\r\n|\r|\n")


class SSEParser:
    """Incremental parser for the text/event-stream format.

    Lines end with LF, CRLF or CR; chunk boundaries may fall anywhere, including between CR and
    LF, inside a line or inside a multi-byte UTF-8 character. Lines starting with a colon are
    comments. Consecutive data lines are joined with a newline; an event is dispatched on an
    empty line.
    """

    def __init__(self) -> None:
        self._buf = b""
        self._skip_lf = False
        self._data: list[str] = []
        self._event = ""
        self.last_event_id: str | None = None
        self.retry_ms: int | None = None
        self._first_line = True

    def feed(self, chunk: bytes) -> list[dict]:
        if self._skip_lf and chunk:
            if chunk[:1] == b"\n":
                chunk = chunk[1:]
            self._skip_lf = False
        buf = self._buf + chunk
        events: list[dict] = []
        pos = 0
        while True:
            m = _EOL.search(buf, pos)
            if m is None:
                break
            if m.group() == b"\r" and m.end() == len(buf):
                self._skip_lf = True        # a CR at the end of a chunk; a following LF belongs to it
            line = buf[pos:m.start()].decode("utf-8", errors="replace")
            pos = m.end()
            self._line(line, events)
        self._buf = buf[pos:]
        return events

    def _line(self, line: str, events: list[dict]) -> None:
        if self._first_line:
            self._first_line = False
            line = line.lstrip("﻿")
        if line == "":
            if self._data:
                events.append({"event": self._event or "message", "data": "\n".join(self._data),
                               "id": self.last_event_id})
            self._data, self._event = [], ""
            return
        if line.startswith(":"):
            return
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data.append(value)
        elif field == "event":
            self._event = value
        elif field == "id":
            if "\x00" not in value:
                self.last_event_id = value
        elif field == "retry":
            if value.isdigit():
                self.retry_ms = int(value)


class WikipediaSource:
    name = "wikipedia"

    def __init__(self, session: aiohttp.ClientSession, url: str, *, counters: Counters, wiki: str = "enwiki",
                 namespaces: list[int] | None = None, include_bots: bool = False,
                 include_types: list[str] | None = None, user_agent: str = "",
                 stall_timeout_s: float = 30.0, gap_silence_s: float = 5.0,
                 backoff_initial_s: float = 1.0, backoff_max_s: float = 60.0,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 clock: Callable[[], float] = time.time, rng: random.Random | None = None,
                 log: Callable[[str], None] = stderr_log):
        parsed = URL(str(url))
        if parsed.scheme not in ("http", "https") or not parsed.host:
            raise ValueError(f"capture.wikipedia.url {url!r} is not an http(s) URL; the default is "
                             "https://stream.wikimedia.org/v2/stream/recentchange")
        if not user_agent or PLACEHOLDER_CONTACT in user_agent:
            raise ValueError(
                "Wikimedia asks clients to identify themselves: set a real contact address in "
                "capture.user_agent, e.g. --set 'capture.user_agent=\"slosh-research/0.2 (contact: <your address>)\"' "
                "or in your YAML config (configs/live-wikipedia.yaml)")
        self.session = session
        self.url = str(url)
        self.counters = counters
        self.wiki = wiki
        self.namespaces = set(int(n) for n in (namespaces if namespaces is not None else [0]))
        self.include_bots = bool(include_bots)
        self.include_types = set(include_types or ["edit", "new"])
        self.user_agent = user_agent
        self.stall_timeout_s = float(stall_timeout_s)
        self.backoff = Backoff(backoff_initial_s, backoff_max_s, rng)
        self.sleep, self.clock, self.log = sleep, clock, log
        self.reconnects = 0
        self.endpoint = parsed.host
        self.last_event_id: str | None = None
        self.last_error: str | None = None
        self.request_headers: list[dict] = []    # headers of every request (diagnostics and tests)
        self._gaps = GapTracker(gap_silence_s)

    def gaps(self) -> list[dict]:
        return list(self._gaps.items)

    def parse(self, data: str) -> RawEvent | None:
        try:
            e = json.loads(data)
        except json.JSONDecodeError:
            self.counters.drop("not_post")
            return None
        if (not isinstance(e, dict) or e.get("type") not in self.include_types or e.get("wiki") != self.wiki
                or e.get("namespace") not in self.namespaces or (e.get("bot") and not self.include_bots)):
            self.counters.drop("not_post")
            return None
        meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
        ident = meta.get("id")
        if not ident:
            rev = e.get("revision") if isinstance(e.get("revision"), dict) else {}
            ident = rev.get("new")
        if ident in (None, ""):
            self.counters.drop("not_post")
            return None
        ts = e.get("timestamp")
        comment = e.get("comment")
        return RawEvent(text=comment if isinstance(comment, str) else "",
                        lang="en" if str(e.get("wiki", "")).startswith("en") else None,
                        src_ts=float(ts) if isinstance(ts, (int, float)) and not isinstance(ts, bool) else None,
                        key=f"{e.get('wiki')}/{ident}")

    async def events(self) -> AsyncIterator[RawEvent]:
        first = True
        while True:
            headers = {"Accept": "text/event-stream", "User-Agent": self.user_agent}
            resumed = self.last_event_id is not None
            if resumed:
                headers["Last-Event-ID"] = self.last_event_id
            if not first:
                self.reconnects += 1
            first = False
            got_frame = False
            connected_at = None
            err = "stream ended"
            parser = SSEParser()
            try:
                timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_connect=30)
                async with self.session.get(self.url, headers=headers, timeout=timeout) as resp:
                    self.request_headers.append(dict(headers))
                    if resp.status != 200:
                        err = f"HTTP {resp.status}"
                    else:
                        connected_at = self.clock()
                        self._gaps.connected(resumed)
                        while True:
                            try:
                                chunk = await asyncio.wait_for(resp.content.readany(), self.stall_timeout_s)
                            except (asyncio.TimeoutError, TimeoutError):
                                err = f"no data for {self.stall_timeout_s:g}s (stall)"
                                break
                            if not chunk:
                                break
                            for sse in parser.feed(chunk):
                                now = self.clock()
                                self.counters.seen += 1
                                self._gaps.event(now)
                                got_frame = True
                                if sse["id"] is not None:
                                    self.last_event_id = sse["id"]
                                ev = self.parse(sse["data"])
                                if ev is not None:
                                    yield ev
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
            delay = self.backoff.next_delay()
            self.log(f"[wikipedia] disconnected from {self.endpoint} ({err}); reconnecting in {delay:.1f}s")
            await self.sleep(delay)
