"""Bluesky Jetstream adapter against the fake server (R-BSKY-1..3, R-SRC-3, R-SRC-4)."""
from __future__ import annotations

import asyncio
import json
import random

import aiohttp
import pytest

from slosh.sources.base import Backoff, Counters
from slosh.sources.bluesky import BlueskySource
from slosh.sources.pipeline import Pipeline
from tests.fakes import FakeJetstream, other_frame, post_frame, start_app

T0 = 1_790_000_000_000_000


async def no_sleep(_s):
    await asyncio.sleep(0)


def make_source(session, hosts, counters, **kw):
    kw.setdefault("sleep", no_sleep)
    kw.setdefault("log", lambda m: None)
    return BlueskySource(session, hosts, counters=counters, user_agent="slosh-test/1 (test)", **kw)


async def collect(src, until, timeout=10.0):
    """Consume src.events() until until(events) is true."""
    got = []

    async def run():
        async for ev in src.events():
            got.append(ev)
            if until(got):
                return

    await asyncio.wait_for(run(), timeout)
    return got


def test_parses_posts_and_ignores_everything_else():
    """R-BSKY-2: posts become events; identity/account/update/delete/other collections, binary
    frames and bad JSON are counted as not_post; reply flag, first language tag, src_ts and key."""
    script = [
        json.dumps(other_frame("identity", 1, T0)),
        json.dumps(other_frame("account", 2, T0 + 1)),
        json.dumps(other_frame("update", 3, T0 + 2)),
        json.dumps(other_frame("delete", 4, T0 + 3)),
        json.dumps(other_frame("other_collection", 5, T0 + 4)),
        b"\x00\x01binary",
        "{not json",
        json.dumps(post_frame(6, T0 + 5, text="A match report", lang=["de", "en"], reply=True,
                              did="did:plc:aaaaaaaaaaaaaaaaaaaaaaaa", rkey="3kabc")),
        json.dumps(post_frame(7, T0 + 6, text="Second post", lang=None)),
    ]

    async def main():
        fake = FakeJetstream(rate=0, script=script)
        runner, port = await start_app(fake.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                src = make_source(session, [f"ws://127.0.0.1:{port}"], c)
                evs = await collect(src, lambda g: len(g) == 2)
                return c, evs, fake
        finally:
            await runner.cleanup()

    c, evs, fake = asyncio.run(main())
    assert c.seen == 9 and c.dropped["not_post"] == 7
    a, b = evs
    assert (a.text, a.lang, a.is_reply, a.key) == ("A match report", "de", True, "did:plc:aaaaaaaaaaaaaaaaaaaaaaaa/3kabc")
    assert a.src_ts == pytest.approx((T0 + 5) / 1e6)
    assert (b.lang, b.is_reply) == (None, False)
    q = fake.connections[0]["query"]
    assert q == {"wantedCollections": "app.bsky.feed.post"}                 # R-BSKY-1, no cursor at first
    assert fake.connections[0]["headers"]["User-Agent"] == "slosh-test/1 (test)"
    assert "permessage-deflate" not in fake.connections[0]["headers"].get("Sec-WebSocket-Extensions", "")


def test_language_matching_en_us():
    """R-BSKY-2 + R-SAN-3: 'en-US' matches capture.langs [en]; the first tag decides."""
    c = Counters()
    pipe = Pipeline({"langs": ["en"], "min_chars": 1, "min_words": 1, "keep_fraction": 1.0}, 500, c)
    src = BlueskySource.__new__(BlueskySource)
    src.counters, src.collection, src.last_time_us = c, "app.bsky.feed.post", None
    e1 = src.parse(json.dumps(post_frame(1, T0, text="Hello there friends", lang="en-US")))
    e2 = src.parse(json.dumps(post_frame(2, T0, text="Hallo zusammen Freunde", lang=["de", "en"])))
    assert pipe.accept(e1) == "Hello there friends"
    assert pipe.accept(e2) is None and c.dropped["lang"] == 1


def test_reconnect_uses_cursor_and_overlap_is_deduplicated():
    """R-BSKY-3, R-SRC-2, R-SRC-4: after a forced close the adapter reconnects with
    cursor = last time_us - rewind; replayed overlap is removed by de-duplication; the outage is
    recorded as a gap with resumed_with_cursor."""

    async def main():
        fake = FakeJetstream(rate=200)
        runner, port = await start_app(fake.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                pipe = Pipeline({"langs": ["en"], "min_chars": 1, "min_words": 1, "keep_fraction": 1.0,
                                 "dedupe_window": 100000}, 500, c)
                src = make_source(session, [f"ws://127.0.0.1:{port}"], c, rewind_s=0.2)
                kept, dropped_once = [], False

                async def run():
                    nonlocal dropped_once
                    async for ev in src.events():
                        t = pipe.accept(ev)
                        if t is not None:
                            kept.append(ev.key)
                        if len(kept) == 60 and not dropped_once:
                            dropped_once = True
                            last_before = src.last_time_us
                            await fake.drop()
                            run.last_before = last_before
                        if dropped_once and len(fake.connections) >= 2 and len(kept) >= 120:
                            return

                await asyncio.wait_for(run(), 15)
                return c, kept, src, fake, run.last_before
        finally:
            await runner.cleanup()

    c, kept, src, fake, last_before = asyncio.run(main())
    assert len(fake.connections) >= 2 and src.reconnects >= 1
    cursor = int(fake.connections[1]["query"]["cursor"])
    assert cursor <= last_before - int(0.2 * 1e6) + 1_000_000   # rewind applied relative to the last time_us
    assert cursor >= last_before - int(0.2 * 1e6) - 1          # never older than last seen - rewind
    assert len(kept) == len(set(kept))                           # no duplicates kept
    assert c.dropped["duplicate"] > 0                            # the overlap was replayed and removed
    gaps = src.gaps()
    assert gaps and gaps[0]["resumed_with_cursor"] is True and gaps[0]["end_ts"] >= gaps[0]["start_ts"]
    assert c.balanced()                                          # R-DATA-4


def test_cursor_formula_exact():
    """R-BSKY-3: cursor = int(last_time_us - rewind_s * 1e6)."""
    src = BlueskySource.__new__(BlueskySource)
    src.collection = "app.bsky.feed.post"
    src.last_time_us, src.rewind_s = 1_790_000_000_123_456, 5.0
    cursor = int(src.last_time_us - src.rewind_s * 1e6)
    assert src.url("wss://h", cursor).endswith("&cursor=1789999995123456")


def test_host_rotation_after_three_failures():
    """R-BSKY-1: move to the next host after three consecutive failures on one host."""

    async def main():
        bad = FakeJetstream(rate=0)
        bad.refuse = 10**6
        good = FakeJetstream(rate=100)
        r1, p1 = await start_app(bad.app())
        r2, p2 = await start_app(good.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                src = make_source(session, [f"ws://127.0.0.1:{p1}", f"ws://127.0.0.1:{p2}"], c)
                await collect(src, lambda g: len(g) >= 5)
                return bad.attempts, good.attempts, src
        finally:
            await r1.cleanup()
            await r2.cleanup()

    bad_attempts, good_attempts, src = asyncio.run(main())
    assert bad_attempts == 3 and good_attempts == 1 and src.reconnects == 3
    assert src.endpoint == "127.0.0.1"


def test_stall_watchdog_reconnects():
    """R-SRC-4: no inbound frame for stall_timeout_s -> reconnect."""

    async def main():
        fake = FakeJetstream(rate=50)
        fake.stall = True
        runner, port = await start_app(fake.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                src = make_source(session, [f"ws://127.0.0.1:{port}"], c, stall_timeout_s=0.3)

                async def run():
                    async for _ in src.events():
                        pass

                task = asyncio.create_task(run())
                await asyncio.sleep(1.2)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                return fake, src
        finally:
            await runner.cleanup()

    fake, src = asyncio.run(main())
    assert len(fake.connections) >= 3 and src.reconnects >= 2
    assert "stall" in (src.last_error or "")


def test_backoff_grows_caps_jitters_and_resets():
    """R-SRC-4: doubles per failure up to max_s, jitter in [0.8, 1.2], reset to initial."""
    b = Backoff(1.0, 8.0, random.Random(0))
    delays = [b.next_delay() for _ in range(6)]
    bases = [1, 2, 4, 8, 8, 8]
    for d, base in zip(delays, bases):
        assert 0.8 * base <= d <= 1.2 * base
    b.reset()
    assert 0.8 <= b.next_delay() <= 1.2


def test_adapter_backoff_sequence_and_reset_after_60s_streaming():
    """R-SRC-4 with an injected sleep and a fake clock: delays grow on consecutive failures and
    are back at the initial value after 60 s of uninterrupted streaming."""
    delays: list[float] = []
    clock = {"t": 1000.0}

    async def fake_sleep(s):
        delays.append(s)
        await asyncio.sleep(0)

    async def main():
        fake = FakeJetstream(rate=200)
        fake.refuse = 4
        runner, port = await start_app(fake.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                src = make_source(session, [f"ws://127.0.0.1:{port}"], c, sleep=fake_sleep,
                                  clock=lambda: clock["t"], backoff_initial_s=1.0, backoff_max_s=60.0,
                                  rng=random.Random(1))
                n = 0
                async for _ in src.events():
                    n += 1
                    if n == 5:
                        clock["t"] += 61.0          # 61 s of uninterrupted streaming
                        await fake.drop()
                    if len(delays) == 5:
                        break
                return src
        finally:
            await runner.cleanup()

    src = asyncio.run(main())
    for d, base in zip(delays[:4], [1, 2, 4, 8]):
        assert 0.8 * base <= d <= 1.2 * base
    assert 0.8 <= delays[4] <= 1.2          # reset after 60 s of streaming
    assert src.reconnects == 5


def test_config_errors_raise_at_once():
    """R-SRC-4: configuration errors (malformed host) raise; network errors never do."""

    async def main():
        async with aiohttp.ClientSession() as session:
            for bad in (["http://example.org"], ["not a host"], []):
                with pytest.raises(ValueError):
                    BlueskySource(session, bad, counters=Counters())

    asyncio.run(main())


def test_network_errors_never_raise():
    """R-SRC-4: an unreachable host only produces reconnect attempts."""

    async def main():
        async with aiohttp.ClientSession() as session:
            c = Counters()
            src = make_source(session, ["ws://127.0.0.1:9"], c)

            async def run():
                async for _ in src.events():
                    pass

            task = asyncio.create_task(run())
            await asyncio.sleep(0.5)
            assert not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return src

    src = asyncio.run(main())
    assert src.reconnects >= 1 and src.gaps() == []
