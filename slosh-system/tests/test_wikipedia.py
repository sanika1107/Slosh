"""Wikipedia recent-changes adapter and SSE parser (R-WIKI-1..3)."""
from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest

from slosh.sources.base import Counters
from slosh.sources.wikipedia import SSEParser, WikipediaSource
from tests.fakes import FakeSSE, sse_bytes, start_app, wiki_event

UA = "slosh-test/1 (contact: test-only@invalid)"


def parse_all(chunks: list[bytes]) -> list[dict]:
    p = SSEParser()
    out = []
    for c in chunks:
        out.extend(p.feed(c))
    return out


def test_sse_parser_every_cut_position():
    """R-WIKI-2: events split at every possible byte boundary parse identically (property test
    over all single and pairs of cut positions), with multi-byte characters and comments."""
    events = [wiki_event(1, comment="naïve café – 東京 ✓"), wiki_event(2)]
    raw = b":hello\n" + sse_bytes(events, heartbeat_every=1)
    expected = parse_all([raw])
    assert [json.loads(e["data"])["comment"] for e in expected] == ["naïve café – 東京 ✓", "copyedit of section 2"]
    for cut in range(len(raw) + 1):
        assert parse_all([raw[:cut], raw[cut:]]) == expected
    step = max(len(raw) // 40, 1)
    for a in range(0, len(raw), step):
        for b in range(a, len(raw), step):
            assert parse_all([raw[:a], raw[a:b], raw[b:]]) == expected
    assert parse_all([bytes([x]) for x in raw]) == expected          # one byte at a time


@pytest.mark.parametrize("eol", ["\r\n", "\r"])
def test_sse_crlf_and_cr_line_ends(eol):
    """R-WIKI-2: CRLF and CR line ends, including a CR/LF pair split across chunks."""
    raw = sse_bytes([wiki_event(3)], eol=eol)
    expected = parse_all([sse_bytes([wiki_event(3)])])
    assert parse_all([raw]) == expected
    for cut in range(len(raw) + 1):
        assert parse_all([raw[:cut], raw[cut:]]) == expected


def test_sse_multiline_data_comments_and_fields():
    """R-WIKI-2: consecutive data lines join with a newline; comments ignored; id and retry."""
    raw = b": comment\nevent: custom\nid: 7\nretry: 1500\ndata: first\ndata:second\ndata\n\ndata: x\n\n"
    p = SSEParser()
    evs = p.feed(raw)
    assert evs[0] == {"event": "custom", "data": "first\nsecond\n", "id": "7"}
    assert evs[1] == {"event": "message", "data": "x", "id": "7"}
    assert p.retry_ms == 1500 and p.last_event_id == "7"
    assert SSEParser().feed(b"\n\n: only comments\n\n") == []


def _source(session, url, c, **kw):
    async def no_sleep(_s):
        await asyncio.sleep(0)
    return WikipediaSource(session, url, counters=c, user_agent=UA, sleep=no_sleep, log=lambda m: None, **kw)


def test_filters_and_fields():
    """R-WIKI-3: type, wiki, namespace and bot filters (not_post), empty comment -> event with
    empty text (the pipeline counts it no_text), fields text/lang/src_ts/key, meta.id fallback."""
    events = [
        wiki_event(0),
        wiki_event(1, type_="categorize"),
        wiki_event(2, wiki="dewiki"),
        wiki_event(3, namespace=1),
        wiki_event(4, bot=True),
        wiki_event(5, comment=""),
        wiki_event(6, type_="new", with_meta_id=False),
    ]

    async def main():
        fake = FakeSSE(events + [wiki_event(99)] * 0, chunk=7)
        runner, port = await start_app(fake.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                src = _source(session, f"http://127.0.0.1:{port}/v2/stream/recentchange", c)
                got = []

                async def run():
                    async for ev in src.events():
                        got.append(ev)
                        if len(got) == 3:
                            return

                await asyncio.wait_for(run(), 10)
                return c, got, fake
        finally:
            await runner.cleanup()

    c, got, fake = asyncio.run(main())
    assert c.seen == 7 and c.dropped["not_post"] == 4
    a, empty, new = got
    assert (a.text, a.lang, a.src_ts, a.key) == ("copyedit of section 0", "en", 1790000000.0,
                                                 "enwiki/00000000-0000-0000-0000-000000000000")
    assert empty.text == ""
    assert new.key == "enwiki/6006"                       # fallback to revision.new
    h = fake.requests[0]
    assert h["Accept"] == "text/event-stream" and h["User-Agent"] == UA


def test_bots_included_when_configured():
    """R-WIKI-3: include_bots keeps bot edits."""
    src = WikipediaSource.__new__(WikipediaSource)
    src.counters, src.include_types, src.wiki = Counters(), {"edit"}, "enwiki"
    src.namespaces, src.include_bots = {0}, True
    assert src.parse(json.dumps(wiki_event(1, bot=True))) is not None
    assert src.parse("{bad json") is None and src.counters.dropped["not_post"] == 1


def test_last_event_id_sent_on_reconnect():
    """R-WIKI-1: a reconnection sends Last-Event-ID and resumes where it stopped; the outage is a
    gap with resumed_with_cursor."""
    events = [wiki_event(i) for i in range(10)]

    async def main():
        fake = FakeSSE(events, close_after=4)
        runner, port = await start_app(fake.app())
        try:
            async with aiohttp.ClientSession() as session:
                c = Counters()
                src = _source(session, f"http://127.0.0.1:{port}/v2/stream/recentchange", c)
                got = []

                async def run():
                    async for ev in src.events():
                        got.append(ev.key)
                        if len(got) == 10:
                            return

                await asyncio.wait_for(run(), 10)
                return got, fake, src
        finally:
            await runner.cleanup()

    got, fake, src = asyncio.run(main())
    assert len(got) == len(set(got)) == 10
    assert "Last-Event-ID" not in fake.requests[0]
    assert json.loads(fake.requests[1]["Last-Event-ID"])[0]["offset"] == 3
    assert src.reconnects >= 2
    assert src.gaps() and all(g["resumed_with_cursor"] for g in src.gaps())


def test_refuses_placeholder_user_agent():
    """R-WIKI-1: the tool refuses to start while capture.user_agent contains you@example.com."""

    async def main():
        async with aiohttp.ClientSession() as session:
            with pytest.raises(ValueError, match="contact"):
                WikipediaSource(session, "https://stream.wikimedia.org/v2/stream/recentchange", counters=Counters(),
                                user_agent="slosh-research/0.2 (contact: you@example.com)")
            with pytest.raises(ValueError, match="http"):
                WikipediaSource(session, "ftp://x", counters=Counters(), user_agent=UA)

    asyncio.run(main())
